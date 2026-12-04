"""Publish representative visibility ROI and template gating from real geometry."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from fiveview.output import png, write_json
from fiveview.roi import file_sha, overlay, product_input, read_mask
from fiveview.types import VIEWS
from fiveview.visibility import Visibility, visibility_rois
from scripts.viewpoint_validation import board


def pair_support(geometry, source_id):
    proof = json.loads((geometry / "pair-transfer-manifest.json").read_text())
    if proof["source_id"] != source_id or "pair_map_sha256" not in proof:
        return {}
    path = geometry / "C4-depth-map.npz"
    if file_sha(path) != proof["pair_map_sha256"]:
        raise ValueError("Historical pair mapping changed")
    with np.load(path, allow_pickle=False) as saved:
        mapping = saved["anchor_xy"]
    target = mapping[..., 0] >= 0
    sx, sy = mapping[target].T
    source = np.zeros_like(target)
    source[sy, sx] = True
    return {"C2": ("C4", source), "C4": ("C2", target)}


def run(data, geometry, output, items):
    if data.resolve() in (output.resolve(), *output.resolve().parents):
        raise ValueError("Output must be outside source data")
    output.mkdir(parents=True, exist_ok=True)
    for name in ("camera_poses", "pointclouds", "correspondence_review", "product_roi", "exclusive_roi",
                 "shared_roi", "global_shared_roi", "unknown_roi", "visibility_confidence",
                 "roi_templates", "template_review_images", "single_view_cases", "partial_view_cases",
                 "all_view_cases", "canonical_surface_review", "five_view_comparisons"):
        (output / name).mkdir(exist_ok=True)
    rows, templates = [], {}
    for item in items:
        case = geometry / item
        path = case / "manifest.json"
        review = json.loads(path.read_text())
        product, originals = product_input(data, review["source_id"])
        partial_support = pair_support(geometry, product.source_id) if item == "end_cap" else {}
        for target, name in (("camera_poses", "camera_poses.png"), ("pointclouds", "surface_pointcloud.ply"),
                             ("correspondence_review", "correspondence_pairs.jpg")):
            shutil.copyfile(case / name, output / target / f"{item}{Path(name).suffix}")
        shutil.copyfile(case / "visibility_review.jpg", output / "template_review_images" / f"{item}.jpg")
        templates[item] = {"status": "BLOCKED", "validated_training_instances": 0, "heldout_instances": 0,
                           "reason": "No fully reviewed physical visibility vector; do not form a reusable template",
                           "template_id": None, "fallback": "instance_geometry_or_block_generation"}
        for i, (view, image, capture, assessed) in enumerate(zip(VIEWS, originals, product.captures, review["views"], strict=True)):
            if file_sha(capture.image) != review["image_sha256"][view]:
                raise ValueError(f"{item} {view}: input changed")
            roi_path = case / view / "roi.png"
            if file_sha(roi_path) != assessed["roi_sha256"]:
                raise ValueError(f"{item} {view}: ROI artifacts changed")
            roi = read_mask(roi_path, image.shape[:2])
            # The camera that supplied a pixel observed it on its own raster. The other states
            # remain unknown without approved per-region correspondences; patch checks do not certify the product.
            vectors = np.zeros((*roi.shape, 5), dtype=np.uint8)
            vectors[..., i][roi] = Visibility.VISIBLE
            if view in partial_support:
                peer, supported = partial_support[view]
                if (supported & ~roi).any():
                    raise ValueError("Known pair-supported surface crosses the instance ROI")
                vectors[..., VIEWS.index(peer)][supported] = Visibility.VISIBLE
            rois = visibility_rois(roi, vectors, i)
            rasters = {"product_roi": roi, "exclusive_roi": rois["exclusive"],
                       "shared_roi": rois["shared"], "global_shared_roi": rois["global"], "unknown_roi": rois["unknown"]}
            for name, raster in rasters.items():
                png(output / name / item / f"{view}.png", raster.astype(np.uint8) * 255)
            png(output / "shared_roi" / item / f"{view}-partially-resolved-support.png",
                (rois["shared_support"] & rois["unknown"]).astype(np.uint8) * 255)
            visibility_confidence = (vectors != Visibility.UNKNOWN).astype(np.float32)
            registration_confidence = np.zeros_like(visibility_confidence)
            if view in partial_support:
                peer, supported = partial_support[view]
                registration_confidence[..., VIEWS.index(peer)][supported] = 1.
            np.savez_compressed(output / "visibility_confidence" / f"{item}-{view}.npz", visibility=vectors,
                                visibility_confidence=visibility_confidence,
                                registration_confidence=registration_confidence)
            rows.append({"item": item, "view": view, "source_id": product.source_id,
                         "product_roi_px": int(roi.sum()), "unknown_roi_px": int(rois["unknown"].sum()),
                         "exclusive_roi_px": 0, "shared_roi_px": 0, "global_shared_roi_px": 0,
                         "partially_resolved_shared_support_px": int((rois["shared_support"] & rois["unknown"]).sum()),
                         "product_roi_status": review["roi_method"], "geometry_status": assessed["state"],
                         "geometry_sha256": file_sha(path)})
        board([[(f"{v} | Product ROI / cross-view UNKNOWN",
                 overlay(im, read_mask(case / v / "roi.png", im.shape[:2]), np.zeros(im.shape[:2], bool)))
                for v, im in zip(VIEWS, originals, strict=True)]], output / "five_view_comparisons" / f"{item}-roi.jpg")
    with (output / "visibility_roi_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (output / "template_generalization_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["item", "status", "template_id", "validated_training_instances",
                                                   "heldout_instances", "reason", "fallback"], lineterminator="\n")
        writer.writeheader()
        writer.writerows({"item": item, **entry} for item, entry in templates.items())
    write_json(output / "template_manifest.json", templates)
    for name in ("defect_transfer_comparison.jpg", "canonical_surface_comparison.jpg",
                 "historical_affine_refinement_comparison.jpg", "pair-transfer-manifest.json"):
        shutil.copyfile(geometry / name, output / "canonical_surface_review" / name)
    write_json(output / "visibility_roi_manifest.json", {"items": items, "rows": rows,
               "verified_exclusive_instances": 0, "verified_shared_complete_five_view_instances": 0,
               "partial_pair_only_regression": "end_cap S0001 C2–C4", "new_model_inferences": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "geometry", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--items", nargs="+", default=["eraser", "mint", "end_cap"])
    args = parser.parse_args()
    run(args.data, args.geometry, args.output, args.items)
