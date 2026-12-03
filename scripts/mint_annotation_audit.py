"""Compare mint ROI methods with independent LabelMe outer and hole labels."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt

from fiveview.mint_roi import label_masks, mint_masks, reviewed_edit_masks, stress_mask
from fiveview.output import write_json
from fiveview.preview import severe_guide
from fiveview.roi import ROIRegistry, file_sha, overlay, product_input



def compare(observed, reference):
    first = observed & ~binary_erosion(observed)
    second = reference & ~binary_erosion(reference)
    distances=np.r_[distance_transform_edt(~first)[second],distance_transform_edt(~second)[first]]
    return {'iou':float((observed&reference).sum()/max(1,(observed|reference).sum())),
            'boundary_p95_px':float(np.percentile(distances,95))}


def run(args):
    product, images = product_input(args.data,args.source_id)
    refs,_,approval=ROIRegistry(args.roi,args.data).apply(product,images)
    rows=[]
    panels=[]
    for capture,image,approved,record in zip(product.captures,images,refs,approval,strict=True):
        ann = args.annotations/(capture.image.stem+'.json')
        if not ann.is_file():
            continue
        annotation=json.loads(ann.read_text())
        if (annotation['imageHeight'],annotation['imageWidth'])!=image.shape[:2] or annotation['imagePath']!=capture.image.name:
            raise ValueError('Annotation image path or dimensions disagree')
        outer,hole=label_masks(annotation,image.shape[:2])
        methods={'M1':mint_masks(image,'contour'),'M2':mint_masks(image)}
        proposed=stress_mask(methods['M2'])
        old_mask,_,_=severe_guide(image,'YW',42)
        old_allowed=methods['M2']['outer']
        alternatives={'M0_same_request_filled_outer':proposed&old_allowed,
                      **{k:proposed&v['allowed'] for k,v in methods.items()}}
        if record['status']=='valid':
            alternatives['M3']=alternatives['M2']&approved
        edits={k:{'final_pixels':int(mask.sum()),'hole_overlap_px':int((mask&hole).sum()),
                   'background_overlap_px':int((mask&~outer).sum()),
                   'area_retention':float(mask.sum()/proposed.sum())} for k,mask in alternatives.items()}
        reviewed=reviewed_edit_masks(image,annotation)
        reviewed_proposal=stress_mask(reviewed)
        safe=reviewed_proposal & reviewed['allowed']
        rows.append({'reviewed_edit':{'final_pixels':int(safe.sum()),'hole_overlap_px':int((safe&hole).sum()),
                                      'background_overlap_px':int((safe&~outer).sum())},'view':capture.view,'source_sha256':file_sha(capture.image),'annotation_sha256':file_sha(ann),
                     'methods':{k:{'outer':compare(m['outer'],outer),'hole':compare(m['hole'],hole),
                                   'surface':compare(m['surface'],outer&~hole)} for k,m in methods.items()},
                     'same_proposal':edits,'historical_m0_guide_overlap_px':int((old_mask&hole).sum())})
        panels.append((capture.view,image,outer,hole,methods['M2'],alternatives['M2']))
    if not rows:
        raise ValueError('No matching independent labels found')
    args.output.mkdir(parents=True,exist_ok=True)
    write_json(args.output/'manifest.json',{'source_id':product.source_id,'views':rows})
    sheet=Image.new('RGB',(1200,len(panels)*262),'white');draw=ImageDraw.Draw(sheet)
    for r,(v,image,outer,hole,masks,edit,safe) in enumerate(panels):
        for c,(name,frame) in enumerate((('original',image),('human outer + hole',overlay(image,outer&~hole,hole)),
                 ('estimated ROI',overlay(image,masks['allowed'],masks['hole'])),('automatic edit',overlay(image,edit,hole)),('reviewed edit',overlay(image,safe,hole)))):
            draw.text((c*240+8,r*262+4),f'{v} {name}',fill='black')
            sheet.paste(Image.fromarray(frame).resize((240,240)),(c*240,r*262+22))
    sheet.save(args.output/'comparison.jpg',quality=94)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('data','roi','annotations','output'):
        cli.add_argument(f'--{name}',type=Path,required=True)
    cli.add_argument('--source-id',required=True)
    run(cli.parse_args())
