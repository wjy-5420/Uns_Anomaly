"""Automatic surface candidate screening from unique bidirectional SIFT matches."""

import cv2
import numpy as np

from .landmark import check_local
from .registration import refine_pose, roi_matches
from .types import Correspondence


def surface_features(image):
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    enhanced=cv2.createCLAHE(2.,(8,8)).apply(gray)
    return cv2.SIFT_create(nfeatures=2500,contrastThreshold=.015).detectAndCompute(enhanced,None)


def unique_matches(first,second):
    ka,da=first; kb,db=second
    if da is None or db is None or min(len(da),len(db))<2:
        empty=np.empty((0,2),float)
        return Correspondence(empty,empty)
    bf=cv2.BFMatcher()
    def filtered(a,b):
        return {m.queryIdx:m.trainIdx for m,n in bf.knnMatch(a,b,k=2) if m.distance<.72*n.distance}
    f,r=filtered(da,db),filtered(db,da)
    selected=[(i,j) for i,j in f.items() if r.get(j)==i]
    a=np.asarray([ka[i].pt for i,j in selected],float).reshape(-1,2)
    b=np.asarray([kb[j].pt for i,j in selected],float).reshape(-1,2)
    return Correspondence(a,b)


def discover_pair(first,second,dense=None,cameras=None,rois=None,radius=16,limit=8):
    sparse=unique_matches(first,second)
    result={'independent_sift_matches':len(sparse.first_xy),'candidates':[],
            'state':'VISIBILITY_UNKNOWN'}
    if rois is None:
        result['reason']='No reviewed per-instance ROI; image feature matches are screening only'
        return result
    sparse=roi_matches(sparse,*rois)
    result['roi_sift_matches']=len(sparse.first_xy)
    result['reason']='No independently verified surface candidate'
    if cameras is None or dense is None:
        result['reason']='Depth or dense correspondence unavailable for this edge'
        return result
    selected=roi_matches(dense,*rois)
    accepted=[]
    for xy,obs in zip(sparse.first_xy,sparse.second_xy,strict=True):
        if any(np.linalg.norm(xy-p)<38 for p in accepted):
            continue
        yy,xx=np.ogrid[:rois[0].shape[0],:rois[0].shape[1]]
        region=(xx-xy[0])**2+(yy-xy[1])**2<=radius**2
        if not region.any() or (region&~rois[0]).any():
            continue
        accepted.append(xy)
        outside=np.linalg.norm(selected.first_xy-xy,axis=1)>64
        training=Correspondence(selected.first_xy[outside],selected.second_xy[outside])
        camera,fit=refine_pose(cameras[0],cameras[1],training)
        _,forward,_=check_local(cameras[0],camera,dense,xy,obs,radius,*rois)
        reverse_matches=Correspondence(dense.second_xy,dense.first_xy)
        _,backward,_=check_local(camera,cameras[0],reverse_matches,obs,xy,radius,*rois[::-1])
        result['candidates'].append({'source_xy':xy.tolist(),'target_sift_xy':obs.tolist(),
                                     'pose_refinement_accepted':fit['accepted'],'forward':forward,'reverse':backward,
                                     'numeric_pass':forward['status']==backward['status']=='visible'})
        if len(accepted)>=limit:
            break
    if any(c['numeric_pass'] for c in result['candidates']):
        result['reason']='Numerical candidate requires surface identity and visibility review'
    return result


def endcap_candidate_roi(image):
    """Conservative rim proposal for inspection without a reviewed instance ROI."""
    from scipy.ndimage import binary_fill_holes
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    _, mask=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    if count<2:
        raise ValueError('No end_cap component')
    selected=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    outer=binary_fill_holes(labels==selected)
    x,y,w,h,area=stats[selected]
    if x<8 or y<8 or x+w>gray.shape[1]-8 or y+h>gray.shape[0]-8:
        raise ValueError('End cap silhouette touches frame boundary')
    inner=cv2.erode(outer.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31))).astype(bool)
    inner[round(y+.04*h):round(y+.83*h),round(x+.25*w):round(x+.83*w)]=False
    return inner
