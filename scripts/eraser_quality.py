"""Run matched eraser HS ablations with the official AnomalyAny adapter."""
import argparse
import json
from pathlib import Path
import resource
import shutil
from time import monotonic

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

from fiveview.anomalyany_cpu import AnomalyAnyCPU, native_region
from fiveview.experiment import resumable_run
from fiveview.output import png, write_json
from fiveview.preview import severe_guide, token_index
from fiveview.roi import file_sha, product_input
from fiveview.scratch import morphology, narrow_scratch_guide, repeat_metrics, scratch_calibration, scratch_guide
from fiveview.surface import validate_surface_edit


def luminance(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(float)


def references(root):
    observations=[]
    serials=sorted((root/'eraser/NG/HS').iterdir())
    for directory in serials[:14]:
        masks=sorted(directory.glob('*.png'))
        for path in masks[:2]:
            imagepath=path.with_suffix('.jpg')
            if not imagepath.exists():
                continue
            image=np.asarray(Image.open(imagepath).convert('RGB'))
            mask=np.asarray(Image.open(path).convert('L'))>0
            if image.shape[:2]!=mask.shape or mask.sum()<64:
                continue
            highpass=luminance(image)-cv2.GaussianBlur(luminance(image),(0,0),3)
            row=morphology(mask,image)
            row.update(repeat_metrics(highpass,mask),product=directory.name,mask=path.name,
                       split='calibration' if directory in serials[:7] else 'evaluation')
            observations.append(row)
    return observations


@resumable_run
def run(args):
    torch.set_num_threads(4)
    output=args.output.resolve()
    if args.data in (output,*output.parents):
        raise ValueError('Output must be outside original data')
    output.mkdir(parents=True,exist_ok=True)
    refs=references(args.data)
    if not refs or not any(r['split']=='evaluation' for r in refs):
        raise ValueError('Real HS calibration and evaluation masks are required')
    typical, _ = scratch_calibration(refs)
    file=output/'manifest.json'
    config={'cases':args.cases,'experiments':args.experiments,'seeds':args.seeds,'models':str(args.models.resolve()),'execution':args.execution}
    state=json.loads(file.read_text()) if file.exists() else {'config':config,'reference':refs,'edits':{}}
    state['config'].setdefault('execution','reuse')
    if args.baseline_on:
        config['baseline_on']=args.baseline_on
    if state['config'] != config:
        raise ValueError('Resume configuration changed')
    reused_runs=[]
    for directory in args.reuse_from:
        report=json.loads((directory/'manifest.json').read_text())
        if report['reference']!=refs or report['config']['models']!=config['models']:
            raise ValueError('Reference split or model directory differs in reused run')
        reused_runs.append((directory,report['edits']))
    editor=None
    normal='a photo of an eraser'
    for case in args.cases:
        product,views=product_input(args.data,case)
        source=views[0]
        image_sha=file_sha(product.captures[0].image)
        variants=list(dict.fromkeys([*args.experiments,*(['E0'] if case in args.baseline_on else [])]))
        for seed in args.seeds:
            baseline,guide,bounds=severe_guide(source,'HS',seed,256)
            left,top,right,bottom=bounds
            region=np.s_[top:bottom,left:right]
            for variant in variants:
                key=f'{product.serial}-{seed}-{variant}'
                folder=output/key
                if key in state['edits']:
                    if state['edits'][key]['source_sha256'] != image_sha or file_sha(folder/'generated.png') != state['edits'][key]['generated_sha256']:
                        raise ValueError('Saved input or result has changed')
                    continue
                mask,condition,edit_fraction=baseline,guide,.25
                prompt=f'{normal} with severe large scratch'
                if variant in ('E1','E8'):
                    prompt=f'{normal} with a fine shallow irregular scratch in the rubber surface'
                if variant=='E2':
                    condition=None
                elif variant=='E3':
                    edit_fraction=.5
                elif variant=='E4':
                    yy,xx=np.indices(mask.shape);y,x=np.nonzero(mask)
                    mask=mask & (((xx-x.mean())/(np.ptp(x)*.51))**2+((yy-y.mean())/(np.ptp(y)*.32))**2 <= 1)
                elif variant=='E5':
                    condition=np.rint(.75*source.astype(float)+.25*guide).astype(np.uint8)
                elif variant=='E9':
                    mask,condition=narrow_scratch_guide(source,baseline,seed,typical)
                elif variant in ('E6','E7','E8'):
                    condition=scratch_guide(source,mask,seed,typical if variant=='E7' else None)
                if condition is not None:
                    condition = np.where(mask[...,None],condition,source)
                found=False
                for reused_dir,records in reused_runs:
                    old=records.get(key)
                    if not old:
                        continue
                    old_folder=reused_dir/key
                    if (old['case']!=case or old['source_sha256']!=image_sha or old['seed']!=seed
                            or old['variant']!=variant or old['prompt']!=prompt
                            or old['edit_fraction']!=edit_fraction):
                        raise ValueError('Reused edit configuration differs')
                    with Image.open(old_folder/'mask.png') as raster:
                        saved_mask=np.asarray(raster.convert('L'))>0
                    with Image.open(old_folder/'guide.png') as raster:
                        saved_guide=np.asarray(raster.convert('RGB'))
                    if (not np.array_equal(saved_mask,mask) or file_sha(old_folder/'mask.png')!=old['mask_sha256']
                            or not np.array_equal(saved_guide,source if condition is None else condition)
                            or file_sha(old_folder/'generated.png')!=old['generated_sha256']):
                        raise ValueError('Reused mask, guide or output fails verification')
                    folder.mkdir(parents=True,exist_ok=True)
                    for name in ('generated.png','mask.png','guide.png','crop.png'):
                        shutil.copyfile(old_folder/name,folder/name)
                    state['edits'][key]={**old,'reused_from':str(old_folder.resolve())}
                    write_json(file,state)
                    found=True
                    break
                if found:
                    continue
                if editor is None:
                    start=monotonic()
                    editor=AnomalyAnyCPU(args.models/'third_party/anomalyany',
                        args.models/'weights/stable-diffusion-v1-5',args.models/'weights/ViT-L-14.pt',
                        variant='fp16',use_clip_loss=False,release_text_encoder=False)
                    state.setdefault('load_seconds_by_session',[]).append(monotonic()-start)
                start=monotonic()
                generated=source.copy()
                generated[region]=editor.edit(source[region],mask[region],prompt=prompt,normal_prompt=normal,
                    detailed_prompt=prompt,token_index=token_index(editor.pipeline.tokenizer,prompt,'scratch'),
                    size=128,steps=4,seed=seed,edit_fraction=edit_fraction,
                    guide_image=condition[region] if condition is not None else None)
                metrics=validate_surface_edit(source,generated,mask,mask)
                residual=luminance(generated)-luminance(source)
                png(folder/'generated.png',generated)
                png(folder/'mask.png',mask.astype(np.uint8)*255)
                png(folder/'guide.png',source if condition is None else condition)
                png(folder/'crop.png',generated[region])
                state['edits'][key]={**metrics,**repeat_metrics(residual,mask), 'case':case,'variant':variant,'seed':seed,
                    'prompt':prompt,'edit_fraction':edit_fraction,'guide_supplied':condition is not None,
                    'mask_sha256':file_sha(folder/'mask.png'),'generated_sha256':file_sha(folder/'generated.png'),
                    'source_sha256':image_sha,'seconds':monotonic()-start,
                    'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
                write_json(file,state)
                if args.execution=='reload':
                    del editor
                    editor=None
            sheet=Image.new('RGB',(200*(len(variants)+1),220),'white');draw=ImageDraw.Draw(sheet)
            for i,v in enumerate(['source',*variants]):
                crop=Image.fromarray(source[region]) if v=='source' else Image.open(output/f'{product.serial}-{seed}-{v}'/'crop.png')
                sheet.paste(crop.resize((200,200)),(i*200,20))
                draw.text((i*200+8,4),v,fill='black')
            sheet.save(output/f'{product.serial}-{seed}-comparison.jpg',quality=94)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('data','output','models'):parser.add_argument(f'--{k}',type=Path,required=True)
    parser.add_argument('--execution',choices=('reuse','reload'),default='reuse')
    parser.add_argument('--experiments',nargs='+',choices=[f'E{x}' for x in range(10)],required=True)
    parser.add_argument('--seeds',nargs='+',type=int,required=True)
    parser.add_argument('--reuse-from',nargs='*',type=Path,default=[])
    parser.add_argument('--baseline-on',nargs='*',default=[])
    parser.add_argument('--cases',nargs='+',required=True)
    run(parser.parse_args())
