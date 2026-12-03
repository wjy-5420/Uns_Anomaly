"""Analyze saved eraser edits against a frozen independent HS reference split."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from fiveview.output import write_json
from fiveview.roi import file_sha, product_input
from fiveview.scratch import morphology, repeat_metrics
from fiveview.surface import validate_surface_edit


def run(args):
    run_report = json.loads((args.run/'manifest.json').read_text())
    rows = []
    source_cache = {}
    for key, row in run_report['edits'].items():
        folder = args.run/key
        if row['case'] not in source_cache:
            product, pictures = product_input(args.data,row['case'])
            source_cache[row['case']] = pictures[0], file_sha(product.captures[0].image)
        image, sha = source_cache[row['case']]
        if sha != row['source_sha256'] or file_sha(folder/'generated.png') != row['generated_sha256']:
            raise ValueError(f'Saved source or output changed: {key}')
        if file_sha(folder/'mask.png') != row['mask_sha256']:
            raise ValueError(f'Saved mask changed: {key}')
        with Image.open(folder/'generated.png') as raster:
            generated = np.asarray(raster.convert('RGB'))
        with Image.open(folder/'mask.png') as raster:
            mask = np.asarray(raster.convert('L'))>0
        metrics = validate_surface_edit(image,generated,mask,mask)
        gray = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype(float)
        out = cv2.cvtColor(generated,cv2.COLOR_RGB2GRAY).astype(float)
        delta = out-gray
        filtered = delta-cv2.GaussianBlur(delta,(0,0),3)
        strong = (np.abs(filtered)>=12)&mask
        morphology_record = None
        dominant_fraction = None
        curve_rms = None
        if strong.sum()>=8:
            # Join nearby relief pixels without counting the added bridge as change.
            connected = cv2.dilate(strong.astype(np.uint8),np.ones((5,5),np.uint8))
            _,labels = cv2.connectedComponents(connected)
            sizes = np.bincount(labels[strong])
            sizes[0] = 0
            dominant = strong & (labels==sizes.argmax())
            dominant_fraction = float(dominant.sum()/strong.sum())
            if dominant.sum()>=8:
                morphology_record=morphology(dominant,generated)
                path=np.array([np.nan if y is None else y for y in morphology_record['path_minor_offsets_px']])
                sample=np.arange(len(path))
                keep=np.isfinite(path)
                if keep.sum()>=4:
                    slope,offset=np.polyfit(sample[keep],path[keep],1)
                    curve_rms=float(np.sqrt(np.mean((path[keep]-(slope*sample[keep]+offset))**2)))
        # Mark weak edits rather than rewarding them for having a small FFT peak.
        y,x=np.nonzero(strong)
        texture = mask & ~(cv2.dilate(strong.astype(np.uint8),np.ones((7,7),np.uint8))>0)
        base_high = gray-cv2.GaussianBlur(gray,(0,0),2)
        out_high = out-cv2.GaussianBlur(out,(0,0),2)
        p,q = base_high[texture],out_high[texture]
        factor = np.linalg.norm(p-p.mean())*np.linalg.norm(q-q.mean()) if p.size else 0
        rows.append({**metrics,**repeat_metrics(filtered,mask),
                     'case':row['case'],'variant':row['variant'],'seed':row['seed'],
                     'strong_pixels':int(strong.sum()),
                     'contrast_p95':float(np.percentile(np.abs(delta[mask]),95)),
                     'strong_extent_px':float(np.hypot(np.ptp(x),np.ptp(y))) if x.size else 0.,
                     'dominant_relief_morphology':morphology_record,
                     'dominant_relief_fraction':dominant_fraction,'curvature_rms_proxy_px':curve_rms,
                     'adjacent_texture_correlation':float((p-p.mean())@(q-q.mean())/factor) if factor>0 else None})
    evaluation = [r for r in run_report['reference'] if r['split']=='evaluation']
    fields = ('major_extent_px','mean_width_proxy_px','width_std_px','signed_contrast',
              'spectral_peak_fraction','direction_peak_fraction','autocorr_7_24px_max')
    bands = {k:[float(x) for x in np.percentile([r[k] for r in evaluation],[10,50,90])] for k in fields}
    args.output.mkdir(parents=True,exist_ok=True)
    write_json(args.output/'manifest.json',{'independent_hs_n':len(evaluation),'reference_percentiles_10_50_90':bands,
             'strong_threshold_gray_levels':12,'rows':rows})
    panels = []
    for case in run_report['config']['cases']:
        serial=case.split('/')[2][1:]
        for seed in run_report['config']['seeds']:
            path=args.run/f'{serial}-{seed}-comparison.jpg'
            if path.is_file():
                panels.append((f'{serial} / seed {seed}',path))
    if not panels:
        return
    with Image.open(panels[0][1]) as first:
        width,height = first.size
    sheet=Image.new('RGB',(width,len(panels)*(height+20)),'white')
    draw=ImageDraw.Draw(sheet)
    for i,(name,file) in enumerate(panels):
        y=i*(height+20)
        draw.text((8,y+4),name,fill='black')
        with Image.open(file) as raster:
            sheet.paste(raster,(0,y+20))
    sheet.save(args.output/'comparison.jpg',quality=94)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','data','output'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    run(parser.parse_args())
