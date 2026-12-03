"""Screen every pair and audit automatic landmarks where signed registration is available."""
import argparse
from itertools import combinations
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import json

from fiveview.auto_surface import discover_pair, surface_features
from fiveview.output import write_json
from fiveview.roi import ROIRegistry, product_input
from fiveview.surface import load_registration
from fiveview.types import Camera, VIEWS


def outcome(result, has_roi, has_geometry):
    if not has_roi:
        return 'ROI_UNVERIFIED'
    if not has_geometry:
        return 'GEOMETRY_NOT_RUN'
    candidates=result['candidates']
    if any(c['numeric_pass'] for c in candidates):
        return 'NUMERIC_CANDIDATE_REVIEW'
    diluted=[x.get('reason','') or '' for c in candidates for x in (c['forward'],c['reverse'])]
    if any('depth' in text.lower() for text in diluted):
        return 'DEPTH_OR_PROJECTION_DISAGREEMENT'
    if not candidates or all('correspondence' in text.lower() for text in diluted):
        return 'INSUFFICIENT_CORRESPONDENCES'
    return 'SURFACE_OR_POSITION_UNCONFIRMED'


def run(args):
    cv2.setNumThreads(2)
    registry=ROIRegistry(args.roi,args.data)
    product_results=[]
    start=monotonic()
    for case in args.cases:
        product,images=product_input(args.data,case)
        masks,_,records=registry.apply(product,images)
        features=[surface_features(im) for im in images]
        report={'source_id':case,'rois':records,'edges':[]}
        registered={}
        for path in args.registration:
            try:
                run_report,cams,pairs,_=load_registration(path,product,images)
            except ValueError:
                continue
            anchor=run_report['anchor_view']
            for view,(matched,_) in pairs.items():
                registered[frozenset({anchor,view})]=(anchor,view,cams,matched)
        if args.pair_geometry:
            path=args.pair_geometry
            paired=json.loads((path/'manifest.json').read_text())
            if paired['source_id']==case and paired['input_hashes_verified']:
                av,bv=paired['anchor_view'],paired['target_view']
                entry=registered[frozenset({av,bv})]
                if entry[:2] != (av,bv):
                    raise ValueError('Pair geometry and stored matches must have the same direction')
                updated=list(entry[2])
                for view in (av,bv):
                    with np.load(path/f'{view}-pair-camera.npz',allow_pickle=False) as d:
                        updated[VIEWS.index(view)]=Camera(*(d[key] for key in ('extrinsic','intrinsic','depth','confidence')))
                registered[frozenset({av,bv})]=(av,bv,updated,entry[3])
        for i,j in combinations(range(5),2):
            view,target=VIEWS[i],VIEWS[j]
            entry=registered.get(frozenset({view,target}))
            cams=dense=None
            if entry is not None:
                view,target,cams,dense=entry;i,j=VIEWS.index(view),VIEWS.index(target)
                cams=(cams[i],cams[j])
            rois=(masks[i],masks[j]) if all(records[k]['status']=='valid' for k in (i,j)) else None
            result=discover_pair(features[i],features[j],dense,cams,rois)
            result.update(anchor=view,target=target,dense_match_count=len(dense.first_xy) if dense else None,
                          outcome=outcome(result,rois is not None,cams is not None),
                          visibility='VISIBILITY_UNKNOWN',physical_surface_verified=False)
            report['edges'].append(result)
        product_results.append(report)
        write_json(args.output,{'products':product_results,'seconds':monotonic()-start})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','roi','output'):parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--registration',type=Path,nargs='*',default=[])
    parser.add_argument('--pair-geometry',type=Path)
    parser.add_argument('--cases',nargs='+',required=True)
    run(parser.parse_args())
