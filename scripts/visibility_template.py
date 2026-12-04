"""Build a visibility template from individually reviewed observations."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from fiveview.output import png, write_json
from fiveview.roi import align_roi, file_sha, product_input, read_mask
from fiveview.types import VIEWS
from fiveview.visibility import template_consensus, verify_split


def observation(data, directory, spec, category, view):
    product, images = product_input(data, spec["source_id"])
    if product.item != category:
        raise ValueError("Template observations must have the same category")
    index = VIEWS.index(view)
    review_path = directory / spec["review"]
    if file_sha(review_path) != spec["review_sha256"]:
        raise ValueError("Template surface approval changed")
    review = json.loads(review_path.read_text())
    if (review.get("source_id") != product.source_id or review.get("view") != view
            or review.get("image_sha256") != file_sha(product.captures[index].image)
            or not review.get("reviewer", "").strip()
            or review.get("physical_visibility_reviewed") is not True):
        raise ValueError("Independent original-pixel visibility review required")
    image = images[index]
    pattern_path, roi_path = directory / spec["pattern"], directory / spec["roi"]
    if file_sha(pattern_path) != review["pattern_sha256"] or file_sha(roi_path) != review["roi_sha256"]:
        raise ValueError("Reviewed visibility rasters changed")
    with Image.open(pattern_path) as raster:
        if raster.mode != "L":
            raise ValueError("Visibility patterns must be a single-channel 0–31 raster")
        pattern = np.asarray(raster)
    roi = read_mask(roi_path, image.shape[:2])
    if (pattern.shape != roi.shape or (pattern > 31).any() or (pattern[~roi] > 0).any()
            or not (pattern > 0).any()
            or ((pattern[pattern > 0] & (1 << (4 - index))) == 0).any()):
        raise ValueError("Expected verified patterns inside their observed source ROI")
    return product.split_key, image, roi, pattern


def warp_pattern(source, target, roi, pattern):
    _, _, fit = align_roi(source, target, roi, np.zeros_like(roi))
    if fit["status"] != "valid":
        return None, fit
    shape = target.shape[:2]
    warped = cv2.warpPerspective(pattern, np.array(fit["original_to_target"]), shape[::-1],
                                 flags=cv2.INTER_NEAREST)
    return warped, fit


def run(args):
    plan = json.loads(args.plan.read_text())
    if args.data.resolve() in (args.output.resolve(), *args.output.resolve().parents):
        raise ValueError("Template output must be outside source data")
    if not plan["calibration_approved"]:
        raise ValueError("Template training requires an approved development split")
    observations = [(spec, observation(args.data, args.plan.parent, spec, plan["category"], plan["view"]))
                    for spec in plan["instances"]]
    verify_split((item[0], spec["split"]) for spec, item in observations)
    if len({item[0] for _, item in observations}) != len(observations):
        raise ValueError("Each physical product contributes at most one template observation")
    train = [entry for entry in observations if entry[0]["split"] == "train"]
    heldout = [entry for entry in observations if entry[0]["split"] != "train"]
    if len(train) < 2 or not heldout:
        raise ValueError("Templates need two calibration products and at least one independent holdout")
    _, (reference_id, reference, reference_roi, original_pattern) = train[0]
    aligned = [original_pattern]
    results = []
    for spec, (_, image, roi, pattern) in train[1:]:
        warped, fit = warp_pattern(image, reference, roi, pattern)
        if warped is not None:
            aligned.append(np.where(reference_roi, warped, 0))
        results.append({"source_id": spec["source_id"], "split": spec["split"], "alignment": fit})
    template, support = template_consensus(aligned)
    for spec, (_, image, roi, pattern) in heldout:
        warped, fit = warp_pattern(reference, image, reference_roi, template)
        row = {"source_id": spec["source_id"], "split": spec["split"], "alignment": fit, "approved": False}
        if warped is not None and warped.any():
            support_mask = warped > 0
            unsupported = support_mask & (pattern == 0)
            differing = support_mask & (warped != pattern)
            row.update(projected_pixels=int(support_mask.sum()), roi_intrusion=int((support_mask & ~roi).sum()),
                       unsupported_pixels=int(unsupported.sum()), incorrect_pattern_pixels=int(differing.sum()))
            row["approved"] = row["incorrect_pattern_pixels"] == 0 and row["roi_intrusion"] == 0
        results.append(row)
    validation = [row for row in results if row["split"] != "train"]
    passing = bool(template.any() and all(row["approved"] for row in validation))
    args.output.mkdir(parents=True, exist_ok=True)
    png(args.output / "pattern.png", template)
    np.savez_compressed(args.output / "support.npz", aligned_support=support, stable=template > 0)
    write_json(args.output / "manifest.json", {"template_id": plan["template_id"], "category": plan["category"],
               "view": plan["view"], "reference_product_id": reference_id, "version": plan["version"],
               "pose_range": [min(s["pose_angle_deg"] for s, _ in train), max(s["pose_angle_deg"] for s, _ in train)],
               "calibration_split": "approved_train", "alignment_method": "SIFT homography held-out",
               "stable_pixels": int((template > 0).sum()), "approved_for_reuse": passing,
               "fallback": "instance_geometry_or_block_generation", "results": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "plan", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    run(p.parse_args())
