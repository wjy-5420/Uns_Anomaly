"""Compare independent PS refinement and canonical residual transfer on a verified pair."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from fiveview.anomalyany_cpu import AnomalyAnyCPU, native_region
from fiveview.output import png, write_json
from fiveview.preview import token_index
from fiveview.shared_patch import (DefectSpec, ViewState, canonical_metrics,
                                   product_eligible, shared_residual)
from fiveview.surface import validate_surface_edit


def run(args):
    torch.set_num_threads(4)
    report=json.loads((args.landmark/'manifest.json').read_text())
    if report['status']!='two_view_landmark_demonstration' or args.output.exists():
        raise ValueError('Use a verified two-view input and a new output path')
    a,b=(report[k] for k in ('anchor_view','target_view'))
    rows={r['view']:r for r in report['views']}
    def raster(v,n,mask=False):
        image=np.asarray(Image.open(args.landmark/v/n).convert('L' if mask else 'RGB'))
        return image>0 if mask else image
    src,tgt=[raster(v,'source.png') for v in (a,b)]
    src_edited,tgt_edited=[raster(v,'generated.png') for v in (a,b)]
    m1,m2=[raster(v,'projected-mask.png',True) for v in (a,b)]
    roi=raster(b,'roi.png',True)
    linear=np.asarray(rows[b]['affine_linear_xy'])
    translation=np.asarray(rows[b]['center_xy'])-linear@np.asarray(report['anchor_xy'])
    affine=np.c_[linear,translation]
    propagated=shared_residual(src,src_edited,m1,tgt,m2,affine)
    png(args.output/'canonical-mask.png',m1.astype(np.uint8)*255)
    delta=(src_edited.astype(np.int16)-src)*m1[...,None]
    np.save(args.output/'canonical-residual.npy',delta)
    png(args.output/'V4.png',propagated)
    states={v:ViewState.GENERATED_VERIFIED if v in (a,b) else ViewState.VISIBILITY_UNKNOWN for v in rows}
    spec=DefectSpec(report['defect_id'], report['source_id'],'end_cap',report['defect_code'],a,
                    'right latch adjacent inner surface',tuple(report['anchor_xy']),
                    'reference original pixel centers; local affine patch',None,
                    'canonical-mask.png','canonical-residual.npy',0.,(2*report['radius_px']+1,)*2,
                    'not externally calibrated',report['seed'],
                    {k:report[k] for k in ('prompt','normal_prompt','size','steps','edit_fraction')},
                    states,{b:{'affine':affine.tolist()}},{v:{k:r.get(k) for k in
                    ('outside_roi_changed_pixels','outside_mask_changed_pixels')} for v,r in rows.items()})
    def evaluate(image):
        return {**validate_surface_edit(tgt,image,m2,roi),
                **canonical_metrics(src,src_edited,tgt,image,m1,m2,affine)}
    results={'spec':asdict(spec),'V2':evaluate(tgt_edited),'V4':evaluate(propagated),
             'V4_method':'composition of actual reference inference residual, no target inference',
             'full_fiveview_approved':product_eligible(states,False,True)}
    write_json(args.output/'manifest.json',results)
    normal,prompt=report['normal_prompt'],report['prompt']
    model=AnomalyAnyCPU(args.models/'third_party/anomalyany',args.models/'weights/stable-diffusion-v1-5',
        args.models/'weights/ViT-L-14.pt',variant='fp16',use_clip_loss=False,release_text_encoder=False)
    x,y,r,d=native_region(m2,report['size']);crop=np.s_[y:d,x:r]
    guided=tgt.copy()
    guided[crop]=model.edit(tgt[crop],m2[crop],prompt=prompt,normal_prompt=normal,detailed_prompt=prompt,
        token_index=token_index(model.pipeline.tokenizer,prompt,'damage'),size=report['size'],
        steps=report['steps'],seed=report['seed'],edit_fraction=report['edit_fraction'],
        guide_image=propagated[crop])
    png(args.output/'V3.png',guided)
    results['V3']=evaluate(guided)
    results['V3_method']='actual target AnomalyAny with projected reference residual as init image'
    write_json(args.output/'manifest.json',results)
    panel=Image.new('RGB',(960,260),'white');draw=ImageDraw.Draw(panel)
    for i,(title,img) in enumerate([('Target source',tgt),('V2 AnomalyAny',tgt_edited),
                                    ('V3 guided AnomalyAny',guided),('V4 transported residual',propagated)]):
        draw.text((i*240+8,5),title,fill='black')
        panel.paste(Image.fromarray(img[crop]).resize((240,240)),(i*240,20))
    panel.save(args.output/'comparison.jpg',quality=94)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('models','landmark','output'):parser.add_argument(f'--{name}',type=Path,required=True)
    run(parser.parse_args())
