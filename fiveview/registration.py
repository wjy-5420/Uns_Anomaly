"""Original-pixel surface diagnostics; optional held-out pose refinement."""
import cv2
import numpy as np

from .geometry import backproject, registration_metrics, registration_samples
from .types import Camera, Correspondence


def within(mask, xy):
    finite = np.isfinite(xy).all(axis=1)
    points = np.rint(np.where(np.isfinite(xy), xy, -1)).astype(int)
    x, y = points.T
    good = finite & (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    selected = np.flatnonzero(good)
    good[selected] &= mask[y[selected], x[selected]]
    return good


def roi_matches(matches, first_roi, second_roi):
    keep = within(first_roi, matches.first_xy) & within(second_roi, matches.second_xy)
    return Correspondence(matches.first_xy[keep], matches.second_xy[keep])


def passes(metrics, minimum=16, median=8., p90=16.):
    return (metrics['reprojectable_matches'] >= minimum
            and metrics['median_reprojection_error_px'] is not None
            and metrics['median_reprojection_error_px'] <= median
            and metrics['p90_reprojection_error_px'] <= p90)


def refine_pose(anchor, target, matches):
    """Keep VGGT K/depth/scale; fit [R|t] on training points, gate on unseen matches."""
    first, second, _, _ = registration_samples(anchor, target, matches)
    report = {'method': 'pnp_ransac_pose_only', 'accepted': False,
              'intrinsics_or_depth_scale_changed': False}
    if len(first) < 48:
        return target, {**report, 'reason': 'need_48_matches_for_train_holdout'}
    order = np.random.default_rng(42).permutation(len(first))
    train, holdout = order[:len(order)*2//3], order[len(order)*2//3:]
    x, y = np.rint(first).astype(int).T
    world = backproject(anchor, first, anchor.depth[y, x]).astype(np.float64)
    cv2.setRNGSeed(42)
    ok, rotation, translation, inliers = cv2.solvePnPRansac(
        world[train], second[train].astype(np.float64), target.intrinsic.astype(np.float64), None,
        flags=cv2.SOLVEPNP_EPNP, iterationsCount=1000, reprojectionError=3., confidence=.999)
    if not ok or inliers is None or len(inliers) < 16:
        return target, {**report, 'reason': 'pnp_failed'}
    rotation, _ = cv2.Rodrigues(rotation)
    candidate = Camera(np.c_[rotation, translation], target.intrinsic.copy(),
                       target.depth, target.confidence)
    validation = Correspondence(first[holdout], second[holdout])
    before = registration_metrics(anchor, target, validation)
    after = registration_metrics(anchor, candidate, validation)
    report.update(train_matches=len(train), train_inliers=len(inliers), holdout_matches=len(holdout),
                  holdout_before=before, holdout_after=after,
                  candidate_extrinsic=candidate.extrinsic.tolist())
    if not passes(after) or after['reprojectable_matches'] != len(holdout):
        return target, {**report, 'reason': 'heldout_threshold_failed'}
    report.update(accepted=True, reason=None)
    return candidate, report


def pair_diagnostics(anchor, target, matches, first_roi, second_roi, refine=False):
    selected = roi_matches(matches, first_roi, second_roi)
    before = registration_metrics(anchor, target, selected)
    camera, refinement = target, {'accepted': False, 'reason': 'not_requested'}
    if refine and not passes(before):
        camera, refinement = refine_pose(anchor, target, selected)
    after = registration_metrics(anchor, camera, selected)
    valid = passes(after) and (passes(before) or refinement['accepted'])
    return camera, selected, {'raw': registration_metrics(anchor, target, matches),
                              'roi_before': before, 'roi_after': after,
                              'refinement': refinement, 'passes_surface_thresholds': valid,
                              'thresholds': {'min_matches': 16, 'median_px': 8., 'p90_px': 16.}}


def reprojection_overlay(image, anchor, target, matches, title):
    _, observed, projected, errors = registration_samples(anchor, target, matches)
    out = image.copy()
    for i in np.linspace(0, max(0, len(errors)-1), min(100, len(errors)), dtype=int):
        q, p = tuple(np.rint(observed[i]).astype(int)), tuple(np.rint(projected[i]).astype(int))
        # Clip drawing by OpenCV, never alter the coordinates used for the metric.
        if max(abs(p[0]), abs(p[1])) > 100000:
            continue
        cv2.line(out, q, p, (255, 160, 0), 1)
        cv2.circle(out, q, 4, (0, 255, 0), -1)
        cv2.circle(out, p, 3, (255, 0, 0), -1)
    cv2.putText(out, title, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 0, 200), 2)
    return out


def coordinate_audit(camera, image_hw, preprocessing=None):
    height, width = image_hw
    xy = np.array([[width*.25, height*.25], [width*.5, height*.5], [width*.75, height*.75]])
    x, y = np.rint(xy).astype(int).T
    world = backproject(camera, xy, camera.depth[y, x])
    from .geometry import reproject
    restored, z = reproject(camera, world)
    error = float(np.max(np.linalg.norm(restored-xy, axis=1)))
    affine_errors = []
    for entry in preprocessing or []:
        affine = np.asarray(entry['original_to_model'])
        homogeneous = np.c_[xy, np.ones(len(xy))]
        affine_errors.append(float(np.max(np.abs(homogeneous @ affine.T @ np.linalg.inv(affine).T-homogeneous))))
    return {'world_to_camera_convention': 'OpenCV [R|t]', 'depth': 'positive camera z, model scale',
            'self_roundtrip_max_px': error, 'rotation_determinant': float(np.linalg.det(camera.extrinsic[:,:3])),
            'intrinsic_focal_positive': bool(camera.intrinsic[0,0]>0 and camera.intrinsic[1,1]>0),
            'positive_roundtrip_depth': bool((z>0).all()), 'resize_crop_affine_roundtrip_max': max(affine_errors, default=0),
            'external_physical_calibration_verified': False}
