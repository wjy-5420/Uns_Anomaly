"""Surface visibility and dataset-label contracts for a five-camera package."""
from enum import IntEnum

import numpy as np

from .shared_patch import ViewState
from .types import VIEWS


class Visibility(IntEnum):
    UNKNOWN = 0
    VISIBLE = 1
    OCCLUDED_VERIFIED = 2
    OUT_OF_VIEW_VERIFIED = 3


def visibility_rois(product_roi, vectors, reference):
    """Partition fully resolved surface vectors by their actual camera subset."""
    if vectors.shape != (*product_roi.shape, len(VIEWS)) or not np.isin(vectors, list(Visibility)).all():
        raise ValueError("Expected five valid visibility states per original image pixel")
    resolved = product_roi & (vectors[..., reference] == Visibility.VISIBLE) & (
        vectors != Visibility.UNKNOWN).all(axis=-1)
    visible = vectors == Visibility.VISIBLE
    code = visible.astype(np.uint8) @ (1 << np.arange(len(VIEWS)-1, -1, -1))
    return {"exclusive": resolved & (visible.sum(axis=-1) == 1),
            "shared": resolved & (visible.sum(axis=-1) >= 2) & (code != 31),
            "shared_support": product_roi & (visible[..., reference]) & (visible.sum(axis=-1) >= 2),
            "global": resolved & (code == 31),
            "unknown": product_roi & ~resolved, "pattern": np.where(resolved, code, 0)}


def template_consensus(aligned_patterns, minimum=2):
    """Keep identical independently verified patterns, with enough supporting products."""
    values = np.asarray(aligned_patterns)
    if (values.ndim != 3 or not np.issubdtype(values.dtype, np.integer)
            or minimum < 2 or not np.isin(values, np.arange(32)).all()):
        raise ValueError("Expected aligned original-grid visibility pattern rasters")
    if len(values) == 0:
        raise ValueError("At least one template observation is required")
    known = values > 0
    count = known.sum(axis=0)
    low = np.where(known, values, 32).min(axis=0)
    agree = (low == values.max(axis=0)) & (count >= minimum)
    return np.where(agree, low, 0).astype(np.uint8), count


def product_label(labels):
    if set(labels) != set(VIEWS) or set(labels.values()) - {"OK", "NG", "UNKNOWN"}:
        raise ValueError("A valid C1–C5 label set is required")
    if "NG" in labels.values():
        return "NG"
    return "OK" if all(value == "OK" for value in labels.values()) else "UNKNOWN"


def raster_label(source, result, mask, visibility, *, verified):
    """Only certified unchanged or localized edited rasters can become labels."""
    if (source.shape != result.shape or source.shape[:2] != mask.shape or mask.dtype != bool
            or source.dtype != np.uint8 or result.dtype != np.uint8):
        raise ValueError("Source, result and binary mask must align")
    if not verified:
        return "UNKNOWN"
    delta = np.any(source != result, axis=-1)
    if visibility == ViewState.VISIBLE_REGISTERED:
        if mask.any() and delta.any() and not (delta & ~mask).any():
            return "NG"
    elif visibility in {ViewState.OCCLUDED_VERIFIED, ViewState.OUT_OF_VIEW_VERIFIED}:
        if not mask.any() and not delta.any():
            return "OK"
    return "UNKNOWN"


def dataset_eligible(labels, physical_review, split_verified):
    label = product_label(labels)
    return bool(physical_review and split_verified and label != "UNKNOWN" and "UNKNOWN" not in labels.values())


def verify_split(groups):
    """Reject the same physical product in multiple dataset partitions."""
    partition = {}
    for product_id, split in groups:
        if not product_id or split not in {"train", "validation", "test"}:
            raise ValueError("Physical product identity and split are required")
        if product_id in partition and partition[product_id] != split:
            raise ValueError(f"Product crosses the split boundary: {product_id}")
        partition[product_id] = split
    return partition


def eligible_generation_patterns(statistics, verified_patterns, *, development_approved):
    """Rank candidate patterns from approved observations within geometric support."""
    if not development_approved:
        return []
    visible = set(np.asarray(verified_patterns).ravel()) - {0}
    return sorted((pattern for pattern in visible if statistics.get(pattern, 0) > 0),
                  key=lambda pattern: (-statistics[pattern], pattern))
