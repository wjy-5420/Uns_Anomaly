"""Project anchor-surface pixels through a shared VGGT-style world frame."""
import numpy as np
from scipy.ndimage import distance_transform_edt

from .types import Camera, Defect, Projection, Rejected


def backproject(camera, xy, z):
    rays = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(camera.intrinsic).T
    rotation, translation = camera.extrinsic[:, :3], camera.extrinsic[:, 3]
    return (rays * z[:, None] - translation) @ np.linalg.inv(rotation).T


def reproject(camera, world):
    xyz = world @ camera.extrinsic[:, :3].T + camera.extrinsic[:, 3]
    uvw = xyz @ camera.intrinsic.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return uvw[:, :2] / uvw[:, 2:3], xyz[:, 2]


def valid_depth(z, confidence, minimum):
    return np.isfinite(z) & (z > 0) & np.isfinite(confidence) & (confidence >= minimum)


def project(defect, cameras, *, min_confidence=1.1, depth_tolerance=0.05,
            min_supported_fraction=0.8, splat_radius=0):
    if not (min_confidence >= 0 and 0 < depth_tolerance < 1
            and 0 < min_supported_fraction <= 1 and splat_radius >= 0):
        raise ValueError("Invalid projection thresholds")
    anchor = cameras[defect.anchor_view]
    y, x = np.nonzero(defect.mask)
    if not len(x):
        raise Rejected("Empty anchor defect")
    source_xy = np.stack((x, y), axis=1)
    depth = anchor.depth[y, x]
    valid = valid_depth(depth, anchor.confidence[y, x], min_confidence)
    if not valid.all():
        raise Rejected("Anchor defect lacks reliable surface depth")
    world = backproject(anchor, source_xy, depth)
    projections = []
    for index, camera in enumerate(cameras):
        height, width = camera.depth.shape
        mapping = np.full((height, width, 2), -1, dtype=np.int32)
        if index == defect.anchor_view:
            mapping[y, x] = source_xy
            projections.append(Projection(defect.mask.copy(), mapping, "visible"))
            continue
        uv, z = reproject(camera, world)
        if not np.isfinite(uv).all() or not np.isfinite(z).all():
            raise Rejected("Nonfinite surface projection")
        inside = (
            (z > 0) & (uv[:, 0] >= -0.5) & (uv[:, 0] < width - 0.5)
            & (uv[:, 1] >= -0.5) & (uv[:, 1] < height - 0.5)
        )
        if not inside.any():
            projections.append(Projection(mapping[..., 0] >= 0, mapping, "out_of_frame"))
            continue
        tx, ty = np.floor(uv[inside] + 0.5).astype(int).T
        z = z[inside]
        observed = camera.depth[ty, tx]
        tolerance = depth_tolerance * np.maximum(z, observed)
        reliable = valid_depth(observed, camera.confidence[ty, tx], min_confidence)
        visible = reliable & (np.abs(z - observed) <= tolerance)
        occluded = reliable & (z - observed > tolerance)
        if (visible | occluded).mean() < min_supported_fraction or (
            not visible.any() and not occluded.all()
        ):
            raise Rejected("Ambiguous visibility or low projection confidence")
        # Write the nearest projected point last when several land on one pixel.
        order = np.argsort(z[visible], kind="stable")[::-1]
        px, py = tx[visible][order], ty[visible][order]
        # Explicitly keep the last (nearest) point without relying on repeated indexing.
        linear = py * width + px
        _, nearest = np.unique(linear[::-1], return_index=True)
        nearest = len(linear) - 1 - nearest
        mapping[py[nearest], px[nearest]] = source_xy[inside][visible][order][nearest]
        mask = mapping[..., 0] >= 0
        if mask.any() and splat_radius:
            distance, nearest_indices = distance_transform_edt(~mask, return_indices=True)
            ny, nx = nearest_indices
            nearest_depth = camera.depth[ny, nx]
            fill = (~mask & (distance <= splat_radius)
                    & valid_depth(camera.depth, camera.confidence, min_confidence)
                    & (np.abs(camera.depth - nearest_depth) <= depth_tolerance * nearest_depth))
            mapping[fill] = mapping[ny[fill], nx[fill]]
            mask |= fill
        projections.append(Projection(mask, mapping, "visible" if mask.any() else "occluded"))
    return projections


def registration_samples(anchor, target, correspondence, *, min_confidence=1.1):
    first, second = correspondence.first_xy, correspondence.second_xy
    if first.ndim != 2 or first.shape[1:] != (2,) or first.shape != second.shape:
        raise ValueError('Expected equal Nx2 original-pixel correspondences')
    finite = np.isfinite(first).all(axis=1) & np.isfinite(second).all(axis=1)
    first, second = first[finite], second[finite]
    x, y = np.rint(first).astype(int).T
    keep = (x >= 0) & (x < anchor.depth.shape[1]) & (y >= 0) & (y < anchor.depth.shape[0])
    x, y = x[keep], y[keep]
    first, second = first[keep], second[keep]
    depth = anchor.depth[y, x]
    valid = valid_depth(depth, anchor.confidence[y, x], min_confidence)
    first, second = first[valid], second[valid]
    projected, z = reproject(target, backproject(anchor, first, depth[valid]))
    errors = np.linalg.norm(projected - second, axis=1)
    keep = (z > 0) & np.isfinite(errors)
    return first[keep], second[keep], projected[keep], errors[keep]


def registration_metrics(anchor, target, correspondence, *, min_confidence=1.1):
    _, _, _, errors = registration_samples(anchor, target, correspondence,
                                           min_confidence=min_confidence)
    return {
        "matches": len(correspondence.first_xy),
        "reprojectable_matches": len(errors),
        "median_reprojection_error_px": float(np.median(errors)) if len(errors) else None,
        "p90_reprojection_error_px": float(np.percentile(errors, 90)) if len(errors) else None,
    }


def mock_cameras(images):
    """Analytic fixture: C2–C4 translate, C5 is behind an occluding plane."""
    result = []
    for index, image in enumerate(images):
        height, width = image.shape[:2]
        extrinsic = np.eye(4)[:3].copy()
        extrinsic[0, 3] = index * (width // 35)
        result.append(Camera(extrinsic, np.eye(3),
                             np.full((height, width), 0.5 if index == 4 else 1.0),
                             np.full((height, width), 2.0)))
    return result
