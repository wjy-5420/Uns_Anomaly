"""Evaluate fresh VGGT/MASt3R pairs on additional end_cap products."""
import argparse
import gc
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from fiveview.auto_surface import discover_pair, endcap_candidate_roi, surface_features
from fiveview.models import MASt3RMatching, VGGTGeometry
from fiveview.output import png, write_json
from fiveview.roi import product_input, overlay, file_sha
from fiveview.types import Camera, Correspondence


def run(args):
    torch.set_num_threads(4)
    out=args.output.resolve()
    if args.data.resolve() in (out,*out.parents):
        raise ValueError('Output must be outside the dataset')
    out.mkdir(parents=True,exist_ok=True)
    cases=[product_input(args.data,case) for case in args.cases]
    items=[]
    weight_hashes={'vggt_sha256':file_sha(args.models/'weights/vggt/model.pt'),
                   'mast3r_sha256':file_sha(args.models/'weights/mast3r/model.safetensors')}
    for product,images in cases:
        a,b=(images[i] for i in (1,3))
        key=out/product.serial
        key.mkdir(exist_ok=True)
        provenance={'source_id':product.source_id,'images':[file_sha(product.captures[i].image) for i in (1,3)],
                    'views':['C2','C4'],'vggt_size':224,'mast3r_size':512,
                    **weight_hashes}
        meta=key/'identity.json'
        if meta.exists() and json.loads(meta.read_text())!=provenance:
            raise ValueError('Pair checkpoint provenance mismatch')
        write_json(meta,provenance)
        items.append((key,provenance,a,b))
    if args.phase in ('match','all'):
        matcher=None
        for key,_,a,b in items:
            matching=key/'matching-time.json'
            if matching.exists():
                if json.loads(matching.read_text())['sha256']!=file_sha(key/'matches.npz'):
                    raise ValueError('Stored correspondences changed')
                continue
            if matcher is None:
                matcher=MASt3RMatching(args.models/'third_party/mast3r',args.models/'weights/mast3r',512)
            start=monotonic()
            m=matcher.match(a,b)
            np.savez_compressed(key/'matches.npz',first_xy=m.first_xy,second_xy=m.second_xy)
            write_json(matching,{'inference_seconds':monotonic()-start,'sha256':file_sha(key/'matches.npz')})
        del matcher
        gc.collect()
    if args.phase in ('geometry','all'):
        geometry=None
        for key,_,a,b in items:
            timing=key/'geometry-time.json'
            if timing.exists():
                cache=json.loads(timing.read_text())['sha256']
                if any(file_sha(key/name)!=digest for name,digest in cache.items()):
                    raise ValueError('Stored pair cameras changed')
                continue
            if geometry is None:
                geometry=VGGTGeometry(args.models/'third_party/vggt',args.models/'weights/vggt/model.pt',224)
            start=monotonic()
            for view,c in zip(('C2','C4'),geometry.infer([a,b]),strict=True):
                np.savez_compressed(key/f'{view}-camera.npz',extrinsic=c.extrinsic,intrinsic=c.intrinsic,
                                    depth=c.depth,confidence=c.confidence)
            write_json(timing,{'inference_seconds':monotonic()-start,
                               'sha256':{v.name:file_sha(v) for v in key.glob('*-camera.npz')}})
        del geometry
        gc.collect()
    if args.phase not in ('audit','all'):
        return
    results=[]
    for key,provenance,a,b in items:
        rois=[endcap_candidate_roi(im) for im in (a,b)]
        with np.load(key/'matches.npz') as d:m=Correspondence(d['first_xy'],d['second_xy'])
        cameras=[]
        for view in ('C2','C4'):
            with np.load(key/f'{view}-camera.npz') as d:
                cameras.append(Camera(*(d[k] for k in ('extrinsic','intrinsic','depth','confidence'))))
        result=discover_pair(surface_features(a),surface_features(b),m,cameras,rois)
        result.update(provenance=provenance,roi_status='unreviewed_conservative_rim_proposal',
                      dense_match_count=len(m.first_xy))
        for v,im,roi in zip(('C2','C4'),(a,b),rois,strict=True):
            png(key/f'{v}-roi.png',overlay(im,roi))
        results.append(result)
        write_json(out/'manifest.json',{'products':results})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('data','models','output'):
        cli.add_argument(f'--{name}',type=Path,required=True)
    cli.add_argument('--phase',choices=('match','geometry','audit','all'),default='all')
    cli.add_argument('--cases',nargs='+',required=True)
    run(cli.parse_args())
