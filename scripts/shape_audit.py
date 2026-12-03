"""Compare affine, homography and depth-based masks for a verified landmark run."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from fiveview.geometry import project
from fiveview.output import png, write_json
from fiveview.types import Camera, Defect, Rejected


def overlap(a,b):
    return float((a&b).sum()/max(1,(a|b).sum()))


def run(source,output):
    report=json.loads((source/'manifest.json').read_text())
    av,bv=report['anchor_view'],report['target_view']
    row=next(r for r in report['views'] if r['view']==bv)
    if row['generation_status']!='real_inference_success':
        raise ValueError('Shape audit requires a validated target')
    def mask(view,name):
        return np.asarray(Image.open(source/view/name).convert('L'))>0
    source_mask,affine=mask(av,'projected-mask.png'),mask(bv,'projected-mask.png')
    roi=mask(bv,'roi.png')
    output.mkdir(parents=True,exist_ok=False)
    with np.load(source/'local-matches.npz') as d:
        first,second=d['source_xy'],d['observed_xy']
    order=np.random.default_rng(42).permutation(len(first))
    train,test=order[::2],order[1::2]
    h,inliers=cv2.findHomography(first[train],second[train],cv2.RANSAC,3.)
    result={'affine_pixels':int(affine.sum()),'affine_holdout_p90_px':row['affine_heldout_p90_px'],
            'n_train':len(train),'n_holdout':len(test)}
    if h is not None:
        p=cv2.perspectiveTransform(first[test,None], h)[:,0]
        q=cv2.perspectiveTransform(second[test,None],np.linalg.inv(h))[:,0]
        hm=cv2.warpPerspective(source_mask.astype(np.uint8),h,(roi.shape[1],roi.shape[0]),
                               flags=cv2.INTER_NEAREST)>0
        result['homography']={'train_inlier_ratio':float(inliers.mean()),
            'heldout_p90_px':float(np.percentile(np.linalg.norm(p-second[test],axis=1),90)),
            'heldout_reverse_p90_px':float(np.percentile(np.linalg.norm(q-first[test],axis=1),90)),
            'raw_pixels':int(hm.sum()),'roi_pixels':int((hm&roi).sum()),'affine_iou':overlap(hm&roi,affine)}
        png(output/'homography.png',(hm&roi).astype(np.uint8)*255)
    cameras=[]
    for view in (av,bv):
        with np.load(source/f'{view}-pair-camera.npz') as d:
            fit=row['pose_refinement_outside_64px']
            ext=fit['candidate_extrinsic'] if view==bv and fit['accepted'] else d['extrinsic']
            cameras.append(Camera(np.asarray(ext),d['intrinsic'],d['depth'],d['confidence']))
    try:
        predicted=project(Defect(0,source_mask,report['defect_code'],{}),cameras)[1]
        m=predicted.mask
        result['depth']={'visibility':predicted.visibility,'raw_pixels':int(m.sum()),
                         'roi_pixels':int((m&roi).sum()),'affine_iou':overlap(m&roi,affine)}
        png(output/'depth_projection.png',(m&roi).astype(np.uint8)*255)
    except Rejected as err:
        result['depth']={'status':'excluded','reason':str(err)}
    write_json(output/'manifest.json',result)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    run(args.source,args.output)
