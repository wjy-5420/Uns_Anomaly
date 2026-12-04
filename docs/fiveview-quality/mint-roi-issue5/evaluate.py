import csv
import hashlib
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from fiveview.mint_roi import label_masks, mint_masks, stress_mask
from fiveview.roi import ROIRegistry, file_sha, product_input
from scripts.mint_annotation_audit import compare

raw, config, ann_root, out = map(Path, sys.argv[1:5])
out.mkdir(parents=True, exist_ok=False)
rows, cases = [], []
registry = ROIRegistry(config, raw)
for serial_dir in sorted(ann_root.iterdir()):
    annotations = sorted(serial_dir.glob('*.json')) if serial_dir.is_dir() else []
    if not annotations:
        continue
    stamps = {p.stem.rsplit('_', 1)[-1] for p in annotations}
    for stamp in sorted(stamps):
        source_id = f'mint/OK/{serial_dir.name}/{stamp}'
        sample, images = product_input(raw, source_id)
        approved, _, records = registry.apply(sample, images)
        for cap, rgb, ref, record in zip(sample.captures, images, approved, records, strict=True):
            annotation = serial_dir / (cap.image.stem + '.json')
            if not annotation.exists():
                continue
            data = json.loads(annotation.read_text())
            assert data['imagePath'] == cap.image.name
            assert (data['imageHeight'], data['imageWidth']) == rgb.shape[:2]
            outer, hole = label_masks(data, rgb.shape[:2])
            initial = mint_masks(rgb)
            proposal = stress_mask(initial)
            variants = [('original', rgb, outer, hole, proposal)]
            if source_id.startswith('mint/OK/S0002/') and cap.view == 'C2':
                y, x = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
                cy, cx = np.argwhere(hole).mean(axis=0)
                shadow = 1 - .60 * np.exp(-((x - cx - 110)/230)**2 - ((y - cy)/140)**2)
                darker = np.rint(rgb * shadow[..., None]).astype(np.uint8)
                left = int(np.where(outer)[1].min()) + 45
                variants += [('synthetic-shadow', darker, outer, hole, proposal),
                             ('synthetic-left-crop', rgb[:, left:], outer[:, left:], hole[:, left:], proposal[:, left:])]
                hole_only = distance_transform_edt(hole & initial['hole']) > 16
                variants.append(('hole-only-request', rgb, outer, hole, hole_only))
            for scenario, img, gold_outer, gold_hole, requested in variants:
                key = f'{serial_dir.name}-{cap.view}-{scenario}'
                case = {'id': key, 'source': source_id, 'view': cap.view, 'scenario': scenario,
                        'source_sha256': file_sha(cap.image), 'annotation_sha256': file_sha(annotation),
                        'proposal_sha256': hashlib.sha256(requested.tobytes()).hexdigest()}
                cases.append(case)
                methods, errors = {}, {}
                for method, impl in [('M1','contour'),('M2','topology')]:
                    try:
                        methods[method] = mint_masks(np.ascontiguousarray(img), impl)
                    except ValueError as exc:
                        errors[method] = str(exc)
                no_hole = np.zeros(requested.shape, dtype=bool)
                if 'M2' in methods:
                    filled = methods['M2']['outer']
                else:
                    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
                    filled = binary_fill_holes(labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])) if n>1 else no_hole
                methods['M0'] = {'allowed': filled, 'hole': no_hole}
                if scenario not in ('original','hole-only-request'):
                    errors['M3'] = 'Original ROI approval does not cover transformed raster'
                elif record['status'] != 'valid' or 'M2' not in methods:
                    errors['M3'] = f"Valid registered ROI required (status: {record['status']})"
                else:
                    m2 = methods['M2']
                    methods['M3'] = {'allowed': m2['allowed'] & ref,
                                     'hole': m2['hole']}
                panels = [('Original', img), ('Manual outer / hole', img.copy())]
                for mask,color in ((gold_outer,(0,235,110)),(gold_hole,(255,55,75))):
                    contours,_=cv2.findContours(mask.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(panels[1][1],contours,-1,color,3)
                for name in ('M0','M1','M2','M3'):
                    row = dict(case, method=name, proposal_px=int(requested.sum()))
                    if name in errors:
                        row.update(status='unavailable', reason=errors[name])
                    else:
                        m = methods[name]
                        edited = requested & m['allowed']
                        hole_miss = edited & gold_hole
                        background_miss = edited & ~gold_outer
                        area = int(edited.sum())
                        status = ('empty' if area == 0 else 'review_required'
                                  if hole_miss.any() or background_miss.any() or area <64 else 'editable_candidate')
                        hole_metrics = compare(m['hole'], gold_hole) if m['hole'].any() else {'iou':0.0,'boundary_p95_px':None}
                        row.update(status=status, final_px=area, hole_fn_px=int(hole_miss.sum()),
                                   background_fn_px=int(background_miss.sum()), retention=area/int(requested.sum()),
                                   hole_iou=hole_metrics['iou'], hole_boundary_p95_px=hole_metrics['boundary_p95_px'])
                        frame=img.copy()
                        for pixels,color in ((edited,(0,225,125)),(hole_miss,(255,20,75)),(background_miss,(255,185,0))):
                            frame[pixels]=color
                        panels.append((f'{name}  {status}',frame))
                    rows.append(row)
                if any(row.get('hole_fn_px',0) or row.get('background_fn_px',0) for row in rows[-4:]):
                    sheet=Image.new('RGB',(320*len(panels),350),'white')
                    d=ImageDraw.Draw(sheet)
                    for i,(title,frame) in enumerate(panels):
                        thumb=Image.fromarray(frame)
                        thumb.thumbnail((320,320))
                        sheet.paste(thumb,(320*i,28))
                        d.text((320*i+5,6),title,fill='black')
                    sheet.save(out/f'{key}-misses.png')
(out/'metrics.json').write_text(json.dumps({'cases':cases,'rows':rows},indent=2)+'\n')
fields=['id','method','status','proposal_px','final_px','hole_fn_px','background_fn_px','retention','hole_iou','hole_boundary_p95_px','reason']
with (out/'review-table.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
from collections import Counter
print(len(cases),len(rows),Counter(row['status'] for row in rows))
