"""Map a single defect through original-pixel cameras and a local surface."""
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import backproject, reproject, valid_depth
from .registration import within
from .shared_patch import ViewState

MIN_CONFIDENCE = 1.1
DEPTH_TOLERANCE = .05
MIN_SUPPORT = .9
MAX_CYCLE_P90 = 6.
MAX_MASK_CYCLE_LOSS = .25


def sample_depth(camera, xy):
    domain = within(np.ones(camera.depth.shape, bool), xy)
    depth = np.full(len(xy), np.nan)
    x, y = np.rint(xy[domain]).astype(int).T
    keep = valid_depth(camera.depth[y, x], camera.confidence[y, x], MIN_CONFIDENCE)
    depth[np.flatnonzero(domain)[keep]] = camera.depth[y[keep], x[keep]]
    return depth


def camera_pose(camera):
    rotation, translation = camera.extrinsic[:, :3], camera.extrinsic[:, 3]
    return -np.linalg.solve(rotation, translation), np.linalg.solve(rotation, [0., 0., 1.])


@dataclass(frozen=True)
class LocalSurface:
    kind: str
    center: np.ndarray
    normal: np.ndarray
    thickness_fraction: float

    def lift(self, camera, xy):
        depth = sample_depth(camera, xy)
        if self.kind == "plane":
            center, _ = camera_pose(camera)
            rays = backproject(camera, xy, np.ones(len(xy))) - center
            with np.errstate(divide="ignore", invalid="ignore"):
                plane_depth = ((self.center - center) @ self.normal) / (rays @ self.normal)
            measured = np.isfinite(depth)
            compatible = (plane_depth > 0) & (np.abs(depth - plane_depth) <= DEPTH_TOLERANCE * depth)
            depth[~(measured & compatible)] = np.nan
            depth[measured & compatible] = plane_depth[measured & compatible]
        return backproject(camera, xy, depth)


def fit_surface(camera, roi, center, radius):
    y, x = np.nonzero(roi)
    xy = np.c_[x, y]
    points = xy[(np.linalg.norm(xy - center, axis=1) <= radius)
                & (xy[:, 0] % 3 == 0) & (xy[:, 1] % 3 == 0)]
    depth = sample_depth(camera, points)
    if np.isfinite(depth).sum() < 32:
        raise ValueError("Local surface has insufficient confident depth")
    world = backproject(camera, points[np.isfinite(depth)], depth[np.isfinite(depth)])
    origin = world.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov((world - origin).T))
    normal = axes[:, 0]
    eye, _ = camera_pose(camera)
    if normal @ (eye - origin) < 0:
        normal = -normal
    width = np.percentile(np.linalg.norm(world - origin, axis=1), 90)
    if width <= 0:
        raise ValueError("Degenerate local surface")
    thickness = float(np.percentile(np.abs((world - origin) @ normal), 90) / width)
    return LocalSurface("plane" if thickness <= .025 else "dense_depth", origin, normal, thickness)


def defect_shape(mask):
    y, x = np.nonzero(mask)
    if len(x) < 3:
        return {"area_px": len(x), "center_xy": None, "length_px": None, "width_px": None, "angle_deg": None}
    xy = np.c_[x, y].astype(float)
    center = xy.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(xy.T))
    extents = np.ptp((xy - center) @ axes, axis=0) + 1
    angle = np.degrees(np.arctan2(axes[1, 1], axes[0, 1])) % 180
    return {"area_px": len(x), "center_xy": center.tolist(), "length_px": float(extents[1]),
            "width_px": float(extents[0]), "angle_deg": float(angle)}


def cycle_error(anchor, target, xy, target_xy):
    target_z = sample_depth(target, target_xy)
    cycle, z = reproject(anchor, backproject(target, target_xy, target_z))
    errors = np.linalg.norm(cycle - xy, axis=1)
    return errors[np.isfinite(errors) & (z > 0)]


def forward_samples(anchor, target, surface, xy):
    uv, expected = reproject(target, surface.lift(anchor, xy))
    inside = within(np.ones(target.depth.shape, bool), uv) & (expected > 0)
    observed = sample_depth(target, uv)
    tolerance = DEPTH_TOLERANCE * np.maximum(expected, observed)
    measured = inside & np.isfinite(observed)
    visible = measured & (np.abs(expected - observed) <= tolerance)
    occluded = measured & (expected - observed > tolerance)
    outside = np.isfinite(expected) & (expected > 0) & np.isfinite(uv).all(axis=1) & ~inside
    return uv, expected, observed, visible, occluded, outside


def dense_mapping(anchor, target, surface, source_mask, target_roi, uv, expected):
    """Inverse-sample original target pixels using measured target depth and verify the round trip."""
    finite = np.isfinite(uv).all(axis=1) & (expected > 0)
    mapping = np.full((*target.depth.shape, 2), -1, dtype=np.int32)
    if not finite.any():
        return mapping, 0
    height, width = target.depth.shape
    lo = np.floor(np.clip(uv[finite].min(axis=0), [0, 0], [width - 1, height - 1])).astype(int)
    hi = np.ceil(np.clip(uv[finite].max(axis=0), [0, 0], [width - 1, height - 1])).astype(int)
    y, x = np.mgrid[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
    xy = np.c_[x.ravel(), y.ravel()]
    target_depth = sample_depth(target, xy)
    source_xy, source_z = reproject(anchor, backproject(target, xy, target_depth))
    measured_source = sample_depth(anchor, source_xy)
    forward_xy, forward_z = reproject(target, surface.lift(anchor, source_xy))
    consistent = (within(source_mask, source_xy) & (source_z > 0) & (forward_z > 0)
                  & (np.abs(source_z - measured_source) <= DEPTH_TOLERANCE * measured_source)
                  & (np.abs(forward_z - target_depth) <= DEPTH_TOLERANCE * target_depth)
                  & (np.linalg.norm(forward_xy - xy, axis=1) <= MAX_CYCLE_P90))
    x, y = xy[consistent].T
    outside_roi = int(np.count_nonzero(~target_roi[y, x]))
    mapping[y, x] = np.rint(source_xy[consistent]).astype(np.int32)
    return mapping, outside_roi


def project_patch(anchor, target, surface, source_mask, target_roi, *, registered, locally_matched,
                  canonical_visibility=None):
    """Keep camera/registration uncertainty distinct from a physically absent defect."""
    y, x = np.nonzero(source_mask)
    xy = np.c_[x, y]
    if not len(x):
        raise ValueError("Canonical mask is empty")
    uv, expected, observed, visible, occluded, outside = forward_samples(anchor, target, surface, xy)
    cycle = cycle_error(anchor, target, xy[visible], uv[visible])
    depth_residual = np.abs(expected[visible] - observed[visible]) / expected[visible]
    mapping = np.full((*target.depth.shape, 2), -1, dtype=np.int32)
    state = ViewState.VISIBILITY_UNKNOWN
    intrusion = None
    mask_cycle_coverage = None
    if registered and outside.all():
        state = ViewState.OUT_OF_VIEW_VERIFIED
    elif registered and (occluded | outside).all():
        state = ViewState.OCCLUDED_VERIFIED
    elif visible.any() and (not registered or not locally_matched):
        state = ViewState.VISIBLE_REGISTRATION_FAILED
    elif registered and locally_matched and visible.any() and (visible | occluded | outside).mean() >= MIN_SUPPORT:
        if len(cycle) >= MIN_SUPPORT * visible.sum() and np.percentile(cycle, 90) <= MAX_CYCLE_P90:
            mapping, intrusion = dense_mapping(anchor, target, surface, source_mask, target_roi, uv, expected)
            kept_y, kept_x = np.nonzero(mapping[..., 0] >= 0)
            mapped_xy = mapping[kept_y, kept_x]
            if len(mapped_xy):
                # Round-trip to the same canonically visible support, allowing a one-pixel raster difference.
                restored = np.zeros_like(source_mask, dtype=np.uint8)
                restored[mapped_xy[:, 1], mapped_xy[:, 0]] = 1
                restored = cv2.dilate(restored, np.ones((3, 3), np.uint8)).astype(bool)
                mask_cycle_coverage = float(restored[y[visible], x[visible]].mean())
            if not intrusion and len(mapped_xy) >= 8 and mask_cycle_coverage >= 1 - MAX_MASK_CYCLE_LOSS:
                state = ViewState.VISIBLE_REGISTERED
            else:
                state = ViewState.VISIBLE_REGISTRATION_FAILED
        else:
            state = ViewState.VISIBLE_REGISTRATION_FAILED
    mask = mapping[..., 0] >= 0
    metrics = {"state": str(state), "visible_samples": int(visible.sum()),
               "occluded_samples": int(occluded.sum()), "out_of_view_samples": int(outside.sum()),
               "unknown_samples": int((~(visible | occluded | outside)).sum()),
               "roi_intrusion_px": intrusion,
               "cycle_p90_px": float(np.percentile(cycle, 90)) if len(cycle) else None,
               "surface_depth_p90_fraction": float(np.percentile(depth_residual, 90)) if len(depth_residual) else None,
               "mask_cycle_coverage": mask_cycle_coverage, **defect_shape(mask)}
    metrics["area_ratio"] = metrics["area_px"] / len(x)
    if state != ViewState.VISIBLE_REGISTERED:
        mapping.fill(-1)
    if canonical_visibility is not None:
        from .visibility import Visibility

        if canonical_visibility.shape != source_mask.shape or canonical_visibility.dtype != np.uint8:
            raise ValueError("Canonical visibility must be an anchor-sized uint8 raster")
        canonical_visibility.fill(Visibility.UNKNOWN)
        if state in {ViewState.VISIBLE_REGISTERED, ViewState.OCCLUDED_VERIFIED, ViewState.OUT_OF_VIEW_VERIFIED}:
            canonical_visibility[y[occluded], x[occluded]] = Visibility.OCCLUDED_VERIFIED
            canonical_visibility[y[outside], x[outside]] = Visibility.OUT_OF_VIEW_VERIFIED
        if state == ViewState.VISIBLE_REGISTERED:
            # Every certified visible canonical pixel needs an inverse-mapped target pixel.
            eligible = np.zeros_like(source_mask)
            eligible[y[visible], x[visible]] = True
            active = mapping[..., 0] >= 0
            sx, sy = mapping[active].T
            drop = active.copy()
            drop[active] = ~eligible[sy, sx]
            mapping[drop] = -1
            sx, sy = mapping[mapping[..., 0] >= 0].T
            canonical_visibility[sy, sx] = Visibility.VISIBLE
            metrics.update(defect_shape(mapping[..., 0] >= 0))
            metrics["area_ratio"] = metrics["area_px"] / len(x)
    return mapping, metrics


def transport_layers(source, layers, target, mapping, *, source_roi=None, target_roi=None):
    """Apply canonical RGB relief in target lighting through its accepted pixel map."""
    from .shared_patch import surface_context

    y, x = np.nonzero(mapping[..., 0] >= 0)
    sx, sy = mapping[y, x].T
    source_light, source_mad = surface_context(source, layers["support"], source_roi)
    target_light, target_mad = surface_context(target, mapping[..., 0] >= 0, target_roi)
    brightness = np.clip((target_light + 8) / (source_light + 8), .65, 1.35)
    contrast = np.clip((target_mad + .5) / (source_mad + .5), .7, 1.3)
    texture = layers["texture"][sy, sx]
    luma = (layers["luminance"][sy, sx] - texture) * brightness + texture * contrast
    rgb_delta = (luma[:, None] + layers["chrominance"][sy, sx]) * layers["alpha"][sy, sx, None]
    result = target.copy()
    result[y, x] = np.rint(np.clip(target[y, x] + rgb_delta, 0, 255)).astype(np.uint8)
    return result
