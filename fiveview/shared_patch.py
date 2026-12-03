"""Canonical surface patch comparison and residual transfer with explicit acceptance."""
from dataclasses import dataclass
from enum import StrEnum

import cv2
import numpy as np


class ViewState(StrEnum):
    VISIBLE_REGISTERED = 'VISIBLE_REGISTERED'
    VISIBLE_REGISTRATION_FAILED = 'VISIBLE_REGISTRATION_FAILED'
    OCCLUDED_VERIFIED = 'OCCLUDED_VERIFIED'
    OUT_OF_VIEW_VERIFIED = 'OUT_OF_VIEW_VERIFIED'
    VISIBILITY_UNKNOWN = 'VISIBILITY_UNKNOWN'
    GENERATION_FAILED = 'GENERATION_FAILED'
    GENERATED_VERIFIED = 'GENERATED_VERIFIED'


@dataclass(frozen=True)
class DefectSpec:
    defect_id: str
    product_id: str
    category: str
    defect_type: str
    reference_view: str
    reference_surface_id: str
    surface_position: tuple[float,float]
    surface_coordinate_system: str
    surface_normal: tuple[float,float,float] | None
    canonical_defect_mask: str
    canonical_defect_texture: str
    defect_orientation: float
    defect_size: tuple[int,int]
    defect_severity: str
    seed: int
    generation_config: dict
    per_view_visibility: dict
    per_view_projection: dict
    per_view_validation: dict


def product_eligible(states, physical_consistency_verified, roi_integrity_verified):
    supported = {ViewState.GENERATED_VERIFIED, ViewState.OCCLUDED_VERIFIED, ViewState.OUT_OF_VIEW_VERIFIED}
    return (set(states) == {'C1','C2','C3','C4','C5'} and all(x in supported for x in states.values())
            and ViewState.GENERATED_VERIFIED in states.values() and physical_consistency_verified
            and roi_integrity_verified)


def warp(raster, matrix, shape, interpolation):
    return cv2.warpAffine(raster,matrix,(shape[1],shape[0]),flags=interpolation)


def shared_residual(source, edited, source_mask, target, target_mask, matrix):
    """Transport an AnomalyAny RGB residual, keeping the target illumination."""
    if source.shape != edited.shape or source.shape[:2] != source_mask.shape:
        raise ValueError('Source images and canonical mask disagree')
    if target.shape[:2] != target_mask.shape or not target_mask.any():
        raise ValueError('Target mask must be nonempty and match the target image')
    delta = (edited.astype(np.float32)-source)*source_mask[...,None]
    weights = warp(source_mask.astype(np.float32),matrix,target_mask.shape,cv2.INTER_LINEAR)
    projected = warp(delta,matrix,target_mask.shape,cv2.INTER_LINEAR)
    keep = target_mask & (weights >= .85)
    if not keep.any():
        raise ValueError('Canonical residual has no supported target pixels')
    result = target.copy()
    result[keep] = np.rint(np.clip(target[keep]+projected[keep]/weights[keep,None],0,255)).astype(np.uint8)
    return result


def canonical_metrics(source, edited, target, target_edit, source_mask, target_mask, matrix):
    first = edited.astype(np.float32)-source
    second = target_edit.astype(np.float32)-target
    inverse = cv2.invertAffineTransform(matrix)
    restored = warp(second,inverse,source_mask.shape,cv2.INTER_LINEAR)
    usable = source_mask & (warp(target_mask.astype(np.float32),inverse,source_mask.shape,cv2.INTER_LINEAR)>.85)
    if not usable.any():
        raise ValueError('No common evaluated surface')
    # Use substantial high-pass residuals so small DC illumination shifts do not define the shape.
    def relief(delta):
        light = cv2.cvtColor(delta,cv2.COLOR_RGB2GRAY)
        return light-cv2.GaussianBlur(light,(0,0),3)
    a,b=relief(first),relief(restored)
    a,b = (np.where(usable,x,0) for x in (a,b))
    a_set,b_set = np.abs(a)>=12,np.abs(b)>=12
    union=(a_set|b_set).sum()
    va,vb=a[usable],b[usable]
    va=va-va.mean();vb=vb-vb.mean()
    denom=np.linalg.norm(va)*np.linalg.norm(vb)
    def shape(mask):
        y, x = np.nonzero(mask)
        if len(x) < 3:
            return None
        xy = np.c_[x, y].astype(float)
        center = xy.mean(axis=0)
        _, axes = np.linalg.eigh(np.cov(xy.T))
        direction = float(np.degrees(np.arctan2(axes[1,-1],axes[0,-1])) % 180)
        components = cv2.connectedComponents(mask.astype(np.uint8))[0]-1
        return {'center_xy':center.tolist(),'direction_deg':direction,'components':components}

    a_shape,b_shape=shape(a_set),shape(b_set)
    displacement=direction_delta=None
    if a_shape is not None and b_shape is not None:
        displacement=float(np.linalg.norm(np.subtract(a_shape['center_xy'],b_shape['center_xy'])))
        angle=abs(a_shape['direction_deg']-b_shape['direction_deg'])
        direction_delta=min(angle,180-angle)
    return {'common_pixels':int(usable.sum()),'strong_relief_iou':float((a_set&b_set).sum()/union) if union else None,
            'highpass_correlation':float(va@vb/denom) if denom else None,
            'reference_strong_pixels':int(a_set.sum()),'target_strong_pixels':int(b_set.sum()),
            'reference_shape':a_shape,'target_shape':b_shape,
            'center_displacement_px':displacement,'axis_displacement_deg':direction_delta}
