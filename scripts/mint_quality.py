"""Run the mint ROI screening and real YW edit on one view per product."""
import argparse
import json
from pathlib import Path
from time import monotonic
import resource

import numpy as np
from PIL import Image, ImageDraw
import torch

from fiveview.anomalyany_cpu import AnomalyAnyCPU, native_region
from fiveview.mint_roi import clip_defect, debris_guide, mint_masks, reviewed_edit_masks, stress_mask
from fiveview.experiment import resumable_run
from fiveview.output import png, write_json
from fiveview.preview import severe_guide, token_index
from fiveview.roi import ROIRegistry, file_sha, overlay, product_input
from fiveview.surface import validate_surface_edit


@resumable_run
def run(args):
    torch.set_num_threads(4)
    output = args.output.resolve()
    if args.data in (output, *output.parents):
        raise ValueError('Output must be outside the dataset')
    output.mkdir(parents=True, exist_ok=True)
    identity = {'products': args.products, 'view': args.view, 'extra_views':args.extra_views, 'roi_only':args.roi_only,
                'annotation_dir':str(args.annotations.resolve()) if args.annotations else None, 'seed': 42, 'steps': 4,
                'size':128, 'roi_config':file_sha(args.roi), 'edit_fraction': .5,
                'weights':str(args.models.resolve()), 'debris_guide':args.guide, 'execution':args.execution, 'prompt':'a photo of a mint with dark debris on its surface'}
    manifest = output/'manifest.json'
    state = json.loads(manifest.read_text()) if manifest.exists() else {'config': identity, 'roi': {}, 'edits': {}}
    state['config'].setdefault('debris_guide',False)
    state['config'].setdefault('execution','reuse')
    state['config'].setdefault('extra_views',[])
    state['config'].setdefault('roi_only',False)
    state['config'].setdefault('annotation_dir',None)
    if state['config'] != identity:
        raise ValueError('Cannot resume with a different configuration')
    registry = ROIRegistry(args.roi, args.data)
    model = None
    for source_id in args.products:
        product, images = product_input(args.data, source_id)
        refs, _, info = registry.apply(product, images)
        for capture, image, ref, ref_info in zip(product.captures, images, refs, info, strict=True):
            key = f'{product.serial}-{capture.view}'
            folder = output/key
            start = monotonic()
            methods = {'M2': mint_masks(image)}
            methods['M1'] = mint_masks(image, 'contour')
            masks = methods['M2']
            reviewed_sha = None
            if args.annotations:
                annotation_path=args.annotations/(capture.image.stem+'.json')
                if annotation_path.is_file():
                    ann=json.loads(annotation_path.read_text())
                    if ann['imagePath']!=capture.image.name or (ann['imageHeight'],ann['imageWidth'])!=image.shape[:2]:
                        raise ValueError('Independent mint annotation provenance differs')
                    masks=reviewed_edit_masks(image,ann)
                    reviewed_sha=file_sha(annotation_path)
            proposed = stress_mask(masks)
            final = clip_defect(proposed, masks['allowed'])
            m0, _, _ = severe_guide(image, 'YW', 42, 256, 'border')
            options = {'M0': m0, 'M1': proposed & methods['M1']['allowed'],
                       'M2': proposed & methods['M2']['allowed']}
            if reviewed_sha is not None:
                options['reviewed_edit'] = final
            if ref_info['status']=='valid':
                options['M3'] = final & ref
            sha = file_sha(capture.image)
            if key in state['edits'] and (state['edits'][key]['input_sha256'] != sha
                    or state['edits'][key].get('annotation_sha256') != reviewed_sha):
                raise ValueError('Resume source raster changed')
            row = {name: {'mask_pixels': int(candidate.sum()), 'hole_pixels': int((candidate&masks['hole']).sum()),
                          'background_pixels': int((candidate&masks['background']).sum())}
                   for name,candidate in options.items()}
            row.update(source_id=source_id, view=capture.view, input_sha256=sha,
                       annotation_sha256=reviewed_sha,
                       proposed_hole_pixels=int((proposed&masks['hole']).sum()),
                       M1_M2_hole_iou=float((masks['hole']&methods['M1']['hole']).sum() /
                                            (masks['hole']|methods['M1']['hole']).sum()),
                       reference_allowed_iou=float((ref&masks['allowed']).sum()/(ref|masks['allowed']).sum())
                       if ref_info['status']=='valid' else None,
                       removed_fraction=1-float(final.sum()/proposed.sum()), roi_seconds=monotonic()-start)
            state['roi'][key] = row
            for name, mask in {**masks,'proposed':proposed,'final':final}.items():
                png(folder/f'{name}.png',mask.astype(np.uint8)*255)
            png(folder/'source.png',image)
            png(folder/'roi-overlay.png',overlay(image,masks['allowed'],masks['hole']|masks['background']))
            write_json(manifest,state)
            if args.roi_only or capture.view not in {args.view, *args.extra_views}:
                continue
            if args.annotations and reviewed_sha is None:
                continue
            if key in state['edits']:
                if file_sha(folder/'generated.png') != state['edits'][key]['generated_sha256']:
                    raise ValueError('Saved generated raster changed')
                continue
            if model is None:
                start = monotonic()
                model = AnomalyAnyCPU(args.models/'third_party/anomalyany',
                    args.models/'weights/stable-diffusion-v1-5',args.models/'weights/ViT-L-14.pt',
                    variant='fp16',use_clip_loss=False,release_text_encoder=args.execution=='release_encoder')
                state.setdefault('load_seconds_by_session',[]).append(monotonic()-start)
            x1,y1,x2,y2 = native_region(final,128)
            region = np.s_[y1:y2,x1:x2]
            start = monotonic()
            out = image.copy()
            prompt = identity['prompt']
            out[region] = model.edit(image[region],final[region],prompt=prompt,
                normal_prompt='a photo of a mint',detailed_prompt=prompt,
                token_index=token_index(model.pipeline.tokenizer,prompt,'debris'),
                size=128,steps=4,seed=42,edit_fraction=.5,
                guide_image=debris_guide(image,final,42)[region] if args.guide else None)
            metrics = validate_surface_edit(image,out,final,masks['allowed'])
            delta = np.max(np.abs(out.astype(np.int16)-image),axis=2)
            png(folder/'generated.png',out)
            png(folder/'changes.png',np.minimum(delta.astype(np.int32)*4,255).astype(np.uint8))
            png(folder/'changed-pixels.png',(delta>0).astype(np.uint8)*255)
            sheet=Image.new('RGB',(1200,264),'white')
            labels=('Original','Allowed ROI + hole','Request crossing rim','Clipped model mask','Actual AnomalyAny')
            panels=(image,overlay(image,masks['allowed'],masks['hole']),overlay(image,proposed),
                    overlay(image,final),out)
            draw=ImageDraw.Draw(sheet)
            for i,(label,panel) in enumerate(zip(labels,panels,strict=True)):
                draw.text((i*240+6,6),label,fill='black')
                sheet.paste(Image.fromarray(panel[region]).resize((240,240)),(i*240,24))
            sheet.save(folder/'comparison.jpg',quality=94)
            state['edits'][key] = {**metrics, 'hole_rgb_abs_sum':int(np.abs(out.astype(np.int16)-image)[masks['hole']].sum()),
                'background_changed_pixels':int((delta[masks['background']]>0).sum()),'region_xyxy':[x1,y1,x2,y2],
                'generation_seconds':monotonic()-start, 'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                'input_sha256':sha,'annotation_sha256':reviewed_sha,'generated_sha256':file_sha(folder/'generated.png')}
            write_json(manifest,state)
            if args.execution != 'reuse':
                del model
                model = None


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data','output','models','roi'):
        parser.add_argument(f'--{key}',type=Path,required=True)
    parser.add_argument('--view',choices=('C1','C2','C3','C4','C5'),default='C1')
    parser.add_argument('--execution',choices=('reuse','reload','release_encoder'),default='reuse')
    parser.add_argument('--annotations',type=Path,help='Generate only views covered by these independent labels')
    parser.add_argument('--roi-only',action='store_true')
    parser.add_argument('--extra-views',nargs='+',choices=('C1','C2','C3','C4','C5'),default=[])
    parser.add_argument('--guide',action='store_true')
    parser.add_argument('products',nargs='+')
    run(parser.parse_args())
