"""Validate saved actual HS inferences and compare a surface-preserving composition."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from fiveview.output import png, write_json
from fiveview.preview import severe_guide
from fiveview.roi import file_sha, product_input
from fiveview.scratch import (
    adaptive_scratch_surface, preserve_scratch_surface, repeat_metrics, scratch_calibration, scratch_zones,
)
from fiveview.surface import validate_surface_edit


def raster(path, mode='RGB'):
    with Image.open(path) as image:
        return np.asarray(image.convert(mode))


def luma(image):
    return cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype(np.float64)


def zone_metrics(source, generated, zones):
    base, out=luma(source),luma(generated)
    mean=lambda x:cv2.GaussianBlur(x,(11,11),1.5)
    a,b=mean(base),mean(out)
    da,db=np.maximum(0,mean(base*base)-a*a),np.maximum(0,mean(out*out)-b*b)
    cov=mean(base*out)-a*b
    ssim=(2*a*b+6.5025)*(2*cov+58.5225)/((a*a+b*b+6.5025)*(da+db+58.5225))
    rgb=np.abs(source.astype(np.int16)-generated)
    delta=rgb.max(axis=-1)
    answers={}
    for name,zone in zones.items():
        if not zone.any():
            raise ValueError(f'Empty measurement zone: {name}')
        answers[name]={'pixels':int(zone.sum()),'changed':int(np.count_nonzero(delta[zone])),
                       'rgb_mae':float(np.mean(rgb[zone])),
                       'luma_abs_p95':float(np.percentile(np.abs(base[zone]-out[zone]),95)),
                       'highpass_mae':float(np.mean(np.abs((base-a-out+b)[zone]))),
                       'local_contrast_mae':float(np.mean(np.abs(np.sqrt(da[zone])-np.sqrt(db[zone])))),
                       'mean_ssim':float(np.mean(ssim[zone]))}
    return answers


def perpendicular_repeat(signal, aperture, core):
    """Maximum correlation across the expected scratch, excluding shifts along it."""
    ys,xs=np.nonzero(core)
    xy=np.c_[xs,ys]
    _,_,directions=np.linalg.svd(xy-xy.mean(axis=0),full_matrices=False)
    ys,xs=np.nonzero(aperture)
    bb=np.s_[ys.min():ys.max()+1,xs.min():xs.max()+1]
    local=np.where(aperture,signal,0)[bb]
    local -= local.mean()
    weighted=local*np.hanning(local.shape[0])[:,None]*np.hanning(local.shape[1])
    power=np.abs(np.fft.fft2(weighted))**2
    corr=np.fft.ifft2(power).real
    y,x=np.meshgrid(np.fft.fftfreq(local.shape[0])*local.shape[0],
                    np.fft.fftfreq(local.shape[1])*local.shape[1],indexing='ij')
    u,v=directions
    transverse=np.abs(x*v[0]+y*v[1])
    longitudinal=np.abs(x*u[0]+y*u[1])
    lags=(transverse>=7)&(transverse<=24)&(longitudinal<=2)
    return float(corr[lags].max(initial=0)/max(corr[0,0],1e-12))


def assets(directory,key,row,source,digest):
    folder=directory/key
    if (row['source_sha256']!=digest or file_sha(folder/'generated.png')!=row['generated_sha256']
            or file_sha(folder/'mask.png')!=row['mask_sha256']):
        raise ValueError(f'Failed image provenance: {key}')
    mask=raster(folder/'mask.png','L')>0
    edit=raster(folder/'generated.png')
    guide=raster(folder/'guide.png')
    if np.any(guide[~mask]!=source[~mask]):
        raise ValueError(f'Guide leakage: {key}')
    validate_surface_edit(source,edit,mask,mask)
    return edit,mask,guide


def run(args):
    records={}
    ref=None
    for directory in args.runs:
        report=json.loads((directory/'manifest.json').read_text())
        if ref is not None and ref!=report['reference']:
            raise ValueError('Real HS reference split differs')
        ref=report['reference']
        for key,row in report['edits'].items():
            if key in records and records[key][1]['generated_sha256']!=row['generated_sha256']:
                raise ValueError(f'Conflicting outputs for {key}')
            records[key]=directory,row
    _, cap = scratch_calibration(ref)
    args.output.mkdir(parents=True,exist_ok=True)
    results={}
    blind={}
    sources={}
    for key,(directory,row) in records.items():
        case=row['case']
        if case not in sources:
            p,images=product_input(args.data,case)
            sources[case]=images[0],file_sha(p.captures[0].image)
        source,digest=sources[case]
        assets(directory,key,row,source,digest)
    for key,(directory,row) in records.items():
        if row['variant']!='E9':
            continue
        case,seed=row['case'],row['seed']
        source,digest=sources[case]
        edit,mask,guide=assets(directory,key,row,source,digest)
        core,allowed,forbidden,distance=scratch_zones(source,guide,mask)
        supported=mask & (distance<7)
        candidate,alpha=preserve_scratch_surface(source,edit,guide,mask,luminance_cap=cap)
        validate_surface_edit(source,candidate,supported,mask)
        folder=args.output/key
        png(folder/'E12.png',candidate)
        png(folder/'alpha.png',np.rint(alpha*255).astype(np.uint8))
        png(folder/'core.png',core.astype(np.uint8)*255)
        baseline,_,bounds=severe_guide(source,'HS',seed,256)
        x,y,right,bottom=bounds
        region=np.s_[y:bottom,x:right]
        zones={'core':core, 'near_scratch':allowed, 'outside_E9_mask':forbidden,
               'baseline_surface_outside_E9':baseline & forbidden}
        adaptive,_=adaptive_scratch_surface(source,edit,guide,mask,luminance_cap=cap)
        validate_surface_edit(source,adaptive,supported,mask)
        if not np.array_equal(adaptive[core], edit[core]):
            raise ValueError(f'E13 did not preserve the E9 core: {key}')
        png(folder/'E13.png',adaptive)
        treatments={'E9':(edit,mask),'E12':(candidate,supported),'E13':(adaptive,supported)}
        prefix=key.rsplit('-',1)[0]
        for variant in ('E0','E2','E6','E7'):
            old_key=f'{prefix}-{variant}'
            if old_key in records:
                loc,entry=records[old_key]
                old,oldmask,_=assets(loc,old_key,entry,source,digest)
                treatments[variant]=(old,oldmask)
        data={}
        for variant,(im,support) in treatments.items():
            delta=luma(im)-luma(source)
            hp=delta-cv2.GaussianBlur(delta,(0,0),3)
            # Fixed E0-sized aperture for all variants.
            checks=validate_surface_edit(source,im,support,baseline)
            data[variant]={**checks,**repeat_metrics(hp,baseline),
                           'zones':zone_metrics(source,im,zones),
                           'transverse_autocorr':perpendicular_repeat(hp,baseline,core),
                           'core_relief_ge_12_px':int(np.count_nonzero((np.abs(hp)>=12)&core))}
        results[key]={'case':case,'seed':seed,'source_sha256':digest,'crop_xyxy':list(bounds),
                      'core_exactly_preserved':True, 'e9_mask_sha256':row['mask_sha256'],
                      'e9_guide_sha256':file_sha(directory/key/'guide.png'),
                      'actual_inference_sha256':{
                          name:records[f'{prefix}-{name}'][1]['generated_sha256']
                          for name in treatments if name not in ('E12','E13')},
                      'candidate_sha256':file_sha(folder/'E12.png'),'adaptive_sha256':file_sha(folder/'E13.png'),'variants':data}
        visible=[('ORIGINAL',source)]
        for variant in ('E0','E7','E9','E12','E13'):
            if variant in treatments:visible.append((variant,treatments[variant][0]))
        delta=np.max(np.abs(adaptive.astype(np.int16)-source),axis=-1)
        heat=cv2.applyColorMap(np.minimum(delta.astype(np.int32)*5,255).astype(np.uint8),cv2.COLORMAP_INFERNO)
        heat=cv2.cvtColor(heat,cv2.COLOR_BGR2RGB)
        visible += [('MODEL MASK',np.repeat(mask[...,None],3,axis=-1).astype(np.uint8)*255),
                    ('E13 CHANGE',heat)]
        def sheet(panels,destination):
            canvas=Image.new('RGB',(256*len(panels),280),'white')
            draw=ImageDraw.Draw(canvas)
            for idx,(label,im) in enumerate(panels):
                draw.text((idx*256+6,5),label,fill='black')
                canvas.paste(Image.fromarray(im[region]),(idx*256,24))
            canvas.save(destination,quality=95)
        sheet(visible,folder/'comparison.jpg')
        choices=sorted(treatments,key=lambda v:hashlib.sha256(f'{key}/review-v1/{v}'.encode()).hexdigest())
        blind[key]={chr(65+i):v for i,v in enumerate(choices)}
        sheet([('ORIGINAL',source)]+[(label,treatments[v][0]) for label,v in blind[key].items()],
              folder/'blind.jpg')
    write_json(args.output/'metrics.json',{'validated_input_inferences':len(records),'new_model_inferences':0,'luminance_cap':cap,
               'reference':ref,'variants':results})
    write_json(args.output/'blind-key.json',blind)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('runs',nargs='+',type=Path)
    run(parser.parse_args())
