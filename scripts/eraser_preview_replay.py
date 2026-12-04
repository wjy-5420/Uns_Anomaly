"""Replay eraser HS inference and verify E12/E13 against all five archived views."""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image, ImageDraw
import torch

from fiveview.anomalyany_cpu import AnomalyAnyCPU
from fiveview.experiment import resumable_run
from fiveview.output import png, write_json
from fiveview.preview import severe_guide, token_index
from fiveview.roi import file_sha, product_input
from fiveview.scratch import (
    adaptive_scratch_surface, narrow_scratch_guide, preserve_scratch_surface, scratch_calibration, scratch_zones,
)
from fiveview.surface import validate_surface_edit
from scripts.eraser_issue1_review import luma, raster, zone_metrics
from scripts.eraser_quality import references


@resumable_run
def run(args):
    torch.set_num_threads(4)
    archive = args.archive
    meta = json.loads((archive/'eraser/product.json').read_text())
    config = json.loads((archive/'run.json').read_text())
    expected = {r['view']:r for r in json.loads((archive/'verification.json').read_text())['checks'] if r['item']=='eraser'}
    if meta['code']!='HS':
        raise ValueError('Expected the archived eraser HS control')
    product,images = product_input(args.data,meta['source_id'])
    typical, cap = scratch_calibration(references(args.data))
    identity={'source_id':product.source_id,'archive_sha256':file_sha(archive/'verification.json'),
              'settings':{k:config[k] for k in ('size','steps','crop_size','edit_fraction','variant','foreground_policy')},
              'prompt':meta['prompt'],'normal_prompt':meta['normal_prompt'],'luminance_cap':cap}
    out=args.output
    manifest=out/'manifest.json'
    state=json.loads(manifest.read_text()) if manifest.exists() else {'identity':identity,'views':{}}
    if state['identity']!=identity:
        raise ValueError('Saved replay identity changed')
    editor=None
    state['new_model_inferences_this_invocation'] = 0
    board=Image.new('RGB',(1280,280*5),'white')
    labels=ImageDraw.Draw(board)
    for i,(capture,source,row) in enumerate(zip(product.captures,images,meta['views'],strict=True)):
        view=capture.view
        checks=expected[view]
        source_sha=file_sha(capture.image)
        baseline_path=archive/row['image']
        if (row['view']!=view or checks['source_sha256']!=source_sha
                or checks['generated_sha256']!=file_sha(baseline_path)):
            raise ValueError('Archive baseline could not be verified against source')
        seed=row['seed']
        baseline,base_guide,bounds=severe_guide(source,'HS',seed,config['crop_size'],config['foreground_policy'])
        if (list(bounds)!=row['region_xyxy'] or not np.array_equal(raster(archive/row['guidance_mask'],'L')>0,baseline)
                or not np.array_equal(raster(archive/row['guide_image']),base_guide)):
            raise ValueError('Archived crop, mask or guide differs from the existing implementation')
        mask,guide=narrow_scratch_guide(source,baseline,seed,typical)
        x,y,right,bottom=bounds
        region=np.s_[y:bottom,x:right]
        base_edit=raster(baseline_path)
        baseline_checks=validate_surface_edit(source,base_edit,baseline,baseline)
        dest=out/view
        previous=state['views'].get(view)
        if previous:
            if (file_sha(dest/'E9.png')!=previous['generated_sha256']
                    or not np.array_equal(raster(dest/'mask.png','L')>0,mask)
                    or not np.array_equal(raster(dest/'guide.png'),guide)):
                raise ValueError('Previously generated narrow replay failed verification')
            edited=raster(dest/'E9.png')
            elapsed=previous['generation_seconds']
        else:
            if editor is None:
                start=monotonic()
                editor=AnomalyAnyCPU(args.models/'third_party/anomalyany',args.models/'weights/stable-diffusion-v1-5',
                     args.models/'weights/ViT-L-14.pt',variant=config['variant'],
                     use_clip_loss=False,release_text_encoder=False)
                state.setdefault('model_load_seconds',[]).append(monotonic()-start)
            start=monotonic()
            edited=source.copy()
            edited[region]=editor.edit(source[region],mask[region],prompt=meta['prompt'],
                normal_prompt=meta['normal_prompt'],detailed_prompt=meta['prompt'],
                token_index=token_index(editor.pipeline.tokenizer,meta['prompt'],'scratches'),
                size=config['size'],steps=config['steps'],seed=seed,edit_fraction=config['edit_fraction'],
                guide_image=guide[region])
            elapsed=monotonic()-start
            state['new_model_inferences_this_invocation'] += 1
            png(dest/'E9.png',edited)
            png(dest/'mask.png',mask.astype(np.uint8)*255)
            png(dest/'guide.png',guide)
        model_checks=validate_surface_edit(source,edited,mask,baseline)
        candidate,alpha=preserve_scratch_surface(source,edited,guide,mask,luminance_cap=cap)
        composed_checks=validate_surface_edit(source,candidate,alpha>0,baseline)
        png(dest/'E12.png',candidate)
        core,near,outside,_=scratch_zones(source,guide,mask)
        adaptive,_=adaptive_scratch_surface(source,edited,guide,mask,luminance_cap=cap)
        adaptive_checks=validate_surface_edit(source,adaptive,alpha>0,baseline)
        if not np.array_equal(adaptive[core],edited[core]):
            raise ValueError(f'E13 did not preserve the E9 core: {view}')
        png(dest/'E13.png',adaptive)
        zones={'core':core,'near':near,'outside':outside}
        state['views'][view]={'seed':seed,'source_sha256':source_sha,
            'baseline_sha256':checks['generated_sha256'],'generated_sha256':file_sha(dest/'E9.png'),
            'composed_sha256':file_sha(dest/'E12.png'),'generation_seconds':elapsed,
            'adaptive_sha256':file_sha(dest/'E13.png'), 'core_exactly_preserved':True,
            'mask_sha256':file_sha(dest/'mask.png'), 'guide_sha256':file_sha(dest/'guide.png'),
            'E0':baseline_checks,'E9':model_checks,'E12':composed_checks,'E13':adaptive_checks,
            'zones':{name:zone_metrics(source,im,zones) for name,im in
                     [('E0',base_edit),('E9',edited),('E12',candidate),('E13',adaptive)]}}
        write_json(manifest,state)
        for j,(label,im) in enumerate([('Original',source),('Archived E0',base_edit),('AnomalyAny E9',edited),
                                      ('Composition E12',candidate),('Composition E13',adaptive)]):
            labels.text((256*j+6,280*i+5),f'{view} {label}',fill='black')
            board.paste(Image.fromarray(im[region]),(256*j,280*i+24))
        board.save(out/'comparison.jpg',quality=94)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','archive','models','output'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    run(parser.parse_args())
