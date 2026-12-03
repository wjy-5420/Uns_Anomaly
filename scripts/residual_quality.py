"""V4-A/B surface compositions and V4-C one-step AnomalyAny refinement."""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image, ImageDraw
import torch

from fiveview.anomalyany_cpu import AnomalyAnyCPU, native_region
from fiveview.experiment import experiment_lock
from fiveview.output import png, write_json
from fiveview.preview import token_index
from fiveview.roi import file_sha
from fiveview.shared_patch import (canonical_metrics, defect_layers, lighting_adjusted_residual,
                                   shared_residual, threshold_audit)
from fiveview.surface import validate_surface_edit


def run(args):
    torch.set_num_threads(4)
    source = args.landmark
    path = source/'manifest.json'
    record = json.loads(path.read_text())
    if record['status'] != 'two_view_landmark_demonstration':
        raise ValueError('A physically reviewed landmark pair is required')
    av,bv = (record[name] for name in ('anchor_view','target_view'))
    rows = {r['view']:r for r in record['views']}
    def read(view, file, mask=False):
        with Image.open(source/view/file) as image:
            array = np.asarray(image.convert('L' if mask else 'RGB'))
        return array>0 if mask else array
    for view in (av,bv):
        if file_sha(source/view/'generated.png') != rows[view]['generated_sha256']:
            raise ValueError('Baseline generated image hash differs')
    base,target = [read(view,'source.png') for view in (av,bv)]
    anchor_edit,independent = [read(view,'generated.png') for view in (av,bv)]
    mask1,mask2 = [read(view,'projected-mask.png',True) for view in (av,bv)]
    roi = read(bv,'roi.png',True)
    linear = np.asarray(rows[bv]['affine_linear_xy'])
    matrix = np.c_[linear,np.array(rows[bv]['center_xy'])-linear@record['anchor_xy']]
    def measure(name, raster, kind):
        file = args.output/f'{name}.png'
        png(file,raster)
        return {**validate_surface_edit(target,raster,mask2,roi),
                **canonical_metrics(base,anchor_edit,target,raster,mask1,mask2,matrix),
                **threshold_audit(base,anchor_edit,target,raster,mask1,mask2,matrix),
                'sha256':file_sha(file),'method':kind}
    results_path=args.output/'manifest.json'
    prior=json.loads(results_path.read_text()) if results_path.exists() else {}
    identity=file_sha(path)
    if prior and prior.get('landmark_sha256')!=identity:
        raise ValueError('Baseline inputs differ from checkpoint')
    layers = defect_layers(base,anchor_edit,mask1)
    np.savez_compressed(args.output/'canonical-layers.npz', **layers)
    raw = shared_residual(base,anchor_edit,mask1,target,mask2,matrix)
    adapted,lighting = lighting_adjusted_residual(base,layers,target,mask2,matrix)
    results={'landmark_sha256':identity,'source_id':record['source_id'],'defect_id':record['defect_id'],
             'pair':[av,bv],'relative_surface_coordinates':'anchor original pixels',
             'fiveview_approved':False,
             'states':{r['view']:'GENERATED_VERIFIED' if r['view'] in (av,bv) else 'VISIBILITY_UNKNOWN'
                       for r in record['views']},
             'V2':measure('V2',independent,'cached real AnomalyAny baseline'),
             'V4-A':measure('V4-A',raw,'residual transfer composition'),
             'V4-B':{**measure('V4-B',adapted,'illumination-adapted composition'),'lighting':lighting}}
    if 'V4-C' in prior:
        results['V4-C']=prior['V4-C']
    write_json(results_path,results)
    size=record['size']
    x,y,right,bottom=native_region(mask2,size)
    region=np.s_[y:bottom,x:right]
    if 'V4-C' in prior:
        saved=args.output/'V4-C.png'
        if file_sha(saved)!=prior['V4-C']['sha256']:
            raise ValueError('Previously refined output hash differs')
        with Image.open(saved) as image:
            adjusted=np.asarray(image.convert('RGB'))
        timing=prior['V4-C']['timing']
    else:
        root=args.models
        started=monotonic()
        editor=AnomalyAnyCPU(root/'third_party/anomalyany',root/'weights/stable-diffusion-v1-5',
                             root/'weights/ViT-L-14.pt',variant='fp16',use_clip_loss=False,release_text_encoder=False)
        timing={'model_load_seconds':monotonic()-started}
        started=monotonic()
        adjusted=target.copy()
        prompt=record['prompt']
        adjusted[region]=editor.edit(target[region],mask2[region],prompt=prompt,
            normal_prompt=record['normal_prompt'],detailed_prompt=prompt,
            token_index=token_index(editor.pipeline.tokenizer,prompt,'damage'),
            size=size,steps=4,seed=record['seed'],edit_fraction=.25,guide_image=adapted[region])
        timing['generation_seconds']=monotonic()-started
    results['V4-C']={**measure('V4-C',adjusted,'real AnomalyAny single denoising step with adapted init image'),
                    'timing':timing}
    write_json(results_path,results)
    image=Image.new('RGB',(1250,275),'white')
    draw=ImageDraw.Draw(image)
    for i,(label,raster) in enumerate((('Target source',target),('V2 AnomalyAny',independent),
          ('V4-A geometry',raw),('V4-B lighting',adapted),('V4-C AnomalyAny',adjusted))):
        draw.text((i*250+8,6),label,fill='black')
        image.paste(Image.fromarray(raster[region]).resize((250,250)),(i*250,25))
    image.save(args.output/'comparison.jpg',quality=95)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('models','landmark','output'):cli.add_argument(f'--{name}',type=Path,required=True)
    args=cli.parse_args()
    with experiment_lock(args.output):
        run(args)
