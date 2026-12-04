"""Generate PS only after a numerical and visual review of an automatic pair."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from fiveview.auto_surface import endcap_candidate_roi
from fiveview.experiment import experiment_lock
from fiveview.geometry import project
from fiveview.landmark import check_local, changed_overlay, comparison, mark
from fiveview.output import png, write_json
from fiveview.registration import refine_pose, roi_matches
from fiveview.roi import file_sha, overlay, product_input
from fiveview.surface import generate_surface_views, validate_surface_edit
from fiveview.types import Camera, Correspondence, Defect, Rejected, VIEWS


def run(args):
    torch.set_num_threads(4)
    review=json.loads(args.review.read_text())
    source_id=review['source_id']
    if review.get('surface_approved') is not True or not review.get('evidence'):
        raise ValueError('A recorded original-image feature review is required')
    candidate_file=args.candidates/'manifest.json'
    entry=next(x for x in json.loads(candidate_file.read_text())['numeric_candidates']
               if x['image']==review['candidate_image'] and x['source_id']==source_id)
    if (file_sha(args.candidates/entry['image'])!=review['candidate_sha256']
            or not entry['numeric_pass'] or entry['pair']!=['C2','C4']):
        raise ValueError('The reviewed candidate provenance differs')
    checkpoint=args.geometry
    identity=json.loads((checkpoint/'identity.json').read_text())
    product,images=product_input(args.data,source_id)
    if identity['source_id']!=source_id or identity['images']!=[file_sha(product.captures[i].image) for i in (1,3)]:
        raise ValueError('Pair input hash differs from checkpoint')
    time=json.loads((checkpoint/'geometry-time.json').read_text())
    cams=[]
    for v in entry['pair']:
        name=f'{v}-camera.npz'
        if time['sha256'][name]!=file_sha(checkpoint/name):
            raise ValueError('Camera artifact hash differs')
        with np.load(checkpoint/name,allow_pickle=False) as values:
            cams.append(Camera(*(values[k] for k in ('extrinsic','intrinsic','depth','confidence'))))
    match=checkpoint/'matches.npz'
    if file_sha(match)!=json.loads((checkpoint/'matching-time.json').read_text())['sha256']:
        raise ValueError('Correspondence artifact hash differs')
    with np.load(match,allow_pickle=False) as values:
        matches=Correspondence(values['first_xy'],values['second_xy'])
    rois=[endcap_candidate_roi(images[i]) for i in (1,3)]
    a,b=map(np.array,(entry['source_xy'],entry['target_sift_xy']))
    matched=roi_matches(matches,*rois)
    outside=np.linalg.norm(matched.first_xy-a,axis=1)>64
    camera,fit=refine_pose(cams[0],cams[1],Correspondence(matched.first_xy[outside],matched.second_xy[outside]))
    second,diagnosis,_=check_local(cams[0],camera,matches,a,b,16,*rois)
    if diagnosis['status']!='visible':
        raise ValueError('Candidate failed regenerated geometry criteria')
    y,x=np.ogrid[:rois[0].shape[0],:rois[0].shape[1]]
    first=(x-a[0])**2+(y-a[1])**2<=16**2
    if (first&~rois[0]).any():
        raise ValueError('Candidate crosses reference ROI')
    try:
        depth_mask=project(Defect(0,first,'PS',{}),[cams[0],camera])[1].mask
    except Rejected as exc:
        raise ValueError(f'Full depth projection could not verify this candidate: {exc}') from exc
    overlap=float((depth_mask&second).sum()/max(1,(depth_mask|second).sum()))
    if overlap < .70 or (depth_mask&~rois[1]).any():
        raise ValueError(f'Full depth projection disagrees with affine or ROI: IoU={overlap:.3f}')
    output=args.output.resolve()
    if args.data.resolve() in (output,*output.parents):
        raise ValueError('Auto-pair output must be outside original data')
    png(output/'C4-depth-mask.png',depth_mask.astype(np.uint8)*255)
    report={'mode':'reviewed_automatic_partial_pair','status':'running','source_id':source_id,
            'defect_id':f'endcap-s{product.serial}-auto-ps','defect_code':'PS','views':[],
            'diagnostic':diagnosis,'depth_affine_iou':overlap,'pose':fit,
            'review':review,'review_sha256':file_sha(args.review),
            'input_hashes':identity['images'],'generated_views':0,
            'full_fiveview_approved':False}
    path=output/'manifest.json'
    previous=json.loads(path.read_text()) if path.exists() else None
    if previous and (previous['review_sha256']!=report['review_sha256'] or previous['input_hashes']!=report['input_hashes']):
        raise ValueError('Saved auto pair configuration differs')
    for i,v in enumerate(VIEWS):
        row={'view':v,'status':'excluded','reason':'VISIBILITY_UNKNOWN','generation_status':'excluded'}
        if i in (1,3):
            j=(i-1)//2
            center=a.tolist() if j==0 else diagnosis['center_xy']
            row.update(status='visible',reason=None,center_xy=center,generation_status='not_run')
            for name,value in (('source',images[i]),('roi',rois[j].astype(np.uint8)*255),
                               ('projected-mask',(first,second)[j].astype(np.uint8)*255),
                               ('landmark-overlay',mark(overlay(images[i],rois[j]),center))):
                png(output/v/f'{name}.png',value)
            if previous:
                prior=previous['views'][i]
                if prior['generation_status']=='real_inference_success':
                    saved=output/v/'generated.png'
                    if file_sha(saved)!=prior['generated_sha256']:
                        raise ValueError('Completed auto pair output hash differs')
                    with Image.open(saved) as image:
                        validate_surface_edit(images[i],np.asarray(image.convert('RGB')),
                                              (first,second)[j],rois[j])
                    row=prior
                    report['generated_views']+=1
        report['views'].append(row)
    write_json(path,report)
    root=args.models
    settings=SimpleNamespace(source=root/'third_party/anomalyany',weights=root/'weights/stable-diffusion-v1-5',
        clip_weights=root/'weights/ViT-L-14.pt',normal_prompt='a photo of an end cap',
        prompt='a photo of an end cap with small surface damage',defect_word='damage',
        variant='fp16',size=128,steps=4,edit_fraction=.5,seed=42)
    empty=np.zeros_like(first)
    generate_surface_views(settings,images,[empty,rois[0],empty,rois[1],empty],
        [empty,first,empty,second,empty],report,output,
        after_edit=lambda src,dst,mask,row:changed_overlay(src,dst,mask,row,output))
    report['status']='generated_partial_pair'
    comparison(output,report['views'])
    write_json(path,report)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('data','models','geometry','candidates','review','output'):
        cli.add_argument(f'--{key}',type=Path,required=True)
    args=cli.parse_args()
    resolved=args.output.resolve()
    if args.data.resolve() in (resolved,*resolved.parents):
        cli.error('Auto-pair output must be outside original data')
    with experiment_lock(resolved):
        run(args)
