"""Screen NG-localized candidate masks without transferring appearance or approving visibility."""
import cv2
import numpy as np

from .types import Correspondence

METHODS = ("bbox", "contour", "sift_affine", "ecc", "local_homography", "mast3r")


def box(mask):
    y, x = np.nonzero(mask)
    if not len(x):
        raise ValueError("Empty product silhouette")
    return np.array((x.min(), y.min(), x.max()+1, y.max()+1), dtype=float)


def bbox_matrix(source, target):
    a, b = box(source), box(target)
    scale = (b[2:]-b[:2])/(a[2:]-a[:2])
    matrix = np.eye(3)
    matrix[:2, :2] = np.diag(scale)
    matrix[:2, 2] = b[:2]-a[:2]*scale
    return matrix


def polygon(matrix, points):
    if not len(points):
        return np.empty((0, 2))
    return cv2.perspectiveTransform(np.asarray(points, np.float64)[:, None], matrix)[:, 0]


def raster_warp(mask, matrix, target_shape):
    return cv2.warpPerspective(mask.astype(np.uint8), matrix, target_shape[::-1],
                               flags=cv2.INTER_NEAREST).astype(bool)


def detached_split(matches):
    """Fit on one spatial tile partition, benchmark on the other."""
    tiles = np.floor(matches.first_xy / 32).astype(int)
    holdout = (tiles[:, 0] + 2*tiles[:, 1]) % 3 == 0
    return tuple(Correspondence(matches.first_xy[select], matches.second_xy[select])
                 for select in (~holdout, holdout))


def contour_matrix(source, target, base):
    """Iterative closest silhouette, initialized by product-box coordinates."""
    from scipy.spatial import cKDTree

    def boundary(mask):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        edge = max(contours, key=cv2.contourArea)[:, 0]
        return edge[::max(1, len(edge)//600)].astype(float)

    a, b = boundary(source), boundary(target)
    tree = cKDTree(b)
    matrix = base
    for _ in range(8):
        distance, index = tree.query(polygon(matrix, a))
        keep = distance <= np.percentile(distance, 70)
        fit, _ = cv2.estimateAffinePartial2D(a[keep], b[index[keep]], method=cv2.RANSAC,
                                            ransacReprojThreshold=4)
        if fit is None:
            return None
        matrix = np.vstack((fit, [0., 0., 1.]))
    return matrix


def ecc_matrix(source, target, source_support, base):
    height, width = target.shape[:2]
    shape = (width, height)
    gray = lambda image: cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    initial = cv2.warpPerspective(gray(source), base, shape)
    uniform = (384, 384)
    scale = np.diag([384/width, 384/height, 1.])
    mask = raster_warp(source_support, base, (height, width)).astype(np.uint8)
    _, fit = cv2.findTransformECC(cv2.resize(gray(target), uniform), cv2.resize(initial, uniform),
                                 np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE,
                                 (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 45, 1.e-5),
                                 inputMask=cv2.resize(mask, uniform, interpolation=cv2.INTER_NEAREST))
    inverse = np.vstack((cv2.invertAffineTransform(fit), [0., 0., 1.]))
    return np.linalg.solve(scale, inverse @ scale) @ base


def affine_fit(matches):
    if len(matches.first_xy) < 8:
        return None
    fit, support = cv2.estimateAffine2D(matches.first_xy, matches.second_xy, method=cv2.RANSAC,
                                       ransacReprojThreshold=4.)
    return np.vstack((fit, [0., 0., 1.])) if fit is not None and support.sum() >= 6 else None


def homography_fit(matches):
    if len(matches.first_xy) < 10:
        return None
    fit, support = cv2.findHomography(matches.first_xy, matches.second_xy, cv2.RANSAC, 4.)
    return fit if fit is not None and support.sum() >= 8 else None


def around(matches, center, radius):
    keep = np.linalg.norm(matches.first_xy-center, axis=1) <= radius
    return Correspondence(matches.first_xy[keep], matches.second_xy[keep])


def assess_transfer(matrix, mask, target_roi, holdout, center):
    metric = {"screen_pass": False, "heldout_count": len(holdout.first_xy)}
    empty = np.zeros_like(target_roi)
    if matrix is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1.e-8:
        return empty, {**metric, "reason": "fit_unavailable_or_singular"}
    width, height = target_roi.shape[1], target_roi.shape[0]
    bounds = box(mask)
    corners = np.array([[bounds[0], bounds[1]], [bounds[2], bounds[1]],
                        [bounds[2], bounds[3]], [bounds[0], bounds[3]]])
    projected = polygon(matrix, corners)
    denominator = np.c_[corners, np.ones(4)] @ matrix[2]
    signed = cv2.contourArea(projected.astype(np.float32), oriented=True)
    if (not np.isfinite(projected).all() or (denominator.min() <= 0 <= denominator.max())
            or signed <= 0 or not cv2.isContourConvex(projected.astype(np.float32))
            or (projected < 0).any() or (projected > [width-1, height-1]).any()):
        return empty, {**metric, "reason": "patch_projection_is_folded_or_outside_frame"}
    projected_mask = raster_warp(mask, matrix, target_roi.shape)
    intrusion = int((projected_mask & ~target_roi).sum())
    local = around(holdout, center, 125.)
    metric.update(intrusion_px=intrusion, projected_area=int(projected_mask.sum()),
                  area_ratio=float(projected_mask.sum()/mask.sum()), local_holdout_count=len(local.first_xy))
    if len(holdout.first_xy):
        errors = np.linalg.norm(polygon(matrix, holdout.first_xy)-holdout.second_xy, axis=1)
        metric["heldout_p90_px"] = float(np.percentile(errors, 90))
    if len(local.first_xy):
        residual = np.linalg.norm(polygon(matrix, local.first_xy)-local.second_xy, axis=1)
        metric["local_p90_px"] = float(np.percentile(residual, 90))
    # A checked point set must span the candidate, not just one faraway texture strip.
    offsets = local.first_xy - center
    spans = len(offsets) >= 4 and (offsets.min(axis=0) < 0).all() and (offsets.max(axis=0) > 0).all()
    if intrusion or not .4 <= metric["area_ratio"] <= 2.5:
        return projected_mask, {**metric, "reason": "product_roi_or_area_check_failed"}
    if (len(holdout.first_xy) < 8 or not spans or metric.get("heldout_p90_px", np.inf) > 12
            or metric.get("local_p90_px", np.inf) > 8):
        return projected_mask, {**metric, "reason": "independent_local_correspondence_gate_failed"}
    return projected_mask, {**metric, "screen_pass": True, "reason": "numerical_transfer_only"}


def compare_transfers(ng, normal, ng_roi, normal_roi, mask, defects, sparse, dense):
    x0, y0, x1, y1 = box(mask)
    center = np.array([(x0+x1-1)/2, (y0+y1-1)/2])
    train, holdout = detached_split(sparse)
    base = bbox_matrix(ng_roi, normal_roi)
    fitters = {
        "bbox": lambda: base,
        "contour": lambda: contour_matrix(ng_roi, normal_roi, base),
        "sift_affine": lambda: affine_fit(train),
        "ecc": lambda: ecc_matrix(ng, normal, ng_roi & ~defects, base),
        "local_homography": lambda: homography_fit(around(train, center, 200.)),
        # Keep the SIFT holdout spatial tiles out of the dense training set too.
        "mast3r": lambda: homography_fit(detached_split(dense)[0]) if dense is not None else None,
    }
    results = {}
    surface_distance = cv2.distanceTransform(ng_roi.astype(np.uint8), cv2.DIST_L2, 5)
    dense_interior = None
    if dense is not None:
        px, py = np.rint(dense.first_xy).astype(int).T
        interior = surface_distance[py, px] >= 8
        dense_interior = Correspondence(dense.first_xy[interior], dense.second_xy[interior])
    for name, fit in fitters.items():
        try:
            matrix = fit()
        except (cv2.error, ValueError, np.linalg.LinAlgError):
            matrix = None
        moved, review = assess_transfer(matrix, mask, normal_roi, holdout, center)
        review["validation_source"] = "spatially_separate_SIFT"
        if (name in {"bbox", "contour"} and dense_interior is not None
                and review["reason"] == "independent_local_correspondence_gate_failed"
                and (review["heldout_count"] < 8 or review["local_holdout_count"] < 4)):
            # These transforms are fitted to silhouettes only. The dense interior
            # checks have no part in their estimation; this does not replace the
            # independent cross-view surface gate later in the pipeline.
            moved, dense_review = assess_transfer(matrix, mask, normal_roi, dense_interior, center)
            review = {**dense_review, "validation_source": "independent_MASt3R_interior",
                      "sift_holdout_count": review["heldout_count"], "sift_local_holdout_count": review["local_holdout_count"]}
        results[name] = moved, review
    return results
