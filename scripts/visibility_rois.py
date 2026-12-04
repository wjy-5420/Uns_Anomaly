"""Publish representative visibility ROI and template gating from real geometry."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
from fiveview.output import png, write_json
from fiveview.roi import file_sha, overlay, product_input, read_mask
from fiveview.types import VIEWS
from fiveview.visibility import Visibility, visibility_rois
from scripts.viewpoint_validation import board, closeup
from scripts.viewpoint_transfer import verified_inputs


def reviewed_patch_vectors(data, case, physical_review):
    _, _, _, _, mappings = verified_inputs(SimpleNamespace(data=data, geometry=case, review=physical_review))
    with np.load(case / "canonical-visibility.npz", allow_pickle=False) as saved:
        anchor = saved["visibility"]
    result = {}
    for view, mapping in zip(VIEWS, mappings, strict=True):
        active = mapping[..., 0] >= 0
        sx, sy = mapping[active].T
        result[view] = active, anchor[sy, sx]
    return result


def color_visibility(image, roi, areas):
    canvas = overlay(image, roi, np.zeros_like(roi))
    for key, color in (("unknown", [245, 172, 32]), ("exclusive", [55, 153, 236]),
                       ("shared", [34, 204, 137]), ("global", [164, 108, 245])):
        mask = areas[key]
        canvas[mask] = np.rint(.53 * image[mask] + .47 * np.asarray(color)).astype(np.uint8)
    partial = areas["shared_support"] & areas["unknown"]
    canvas[partial] = [242, 93, 181]
    return canvas


def pair_support(geometry, source_id):
    proof_path = geometry / "pair-transfer-manifest.json"
    if not proof_path.is_file():
        return {}
    proof = json.loads(proof_path.read_text())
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


def run(data, geometry, output, items, physical_reviews=None):
    if data.resolve() in (output.resolve(), *output.resolve().parents):
        raise ValueError("Output must be outside source data")
    output.mkdir(parents=True, exist_ok=True)
    for name in ("camera_poses", "pointclouds", "correspondence_review", "product_roi", "exclusive_roi",
                 "shared_roi", "global_shared_roi", "unknown_roi", "visibility_confidence",
                 "roi_templates", "template_review_images", "single_view_cases", "partial_view_cases",
                 "all_view_cases", "canonical_surface_review", "five_view_comparisons"):
        (output / name).mkdir(exist_ok=True)
    rows, templates = [], {}
    has_partial_baseline = False
    for item in items:
        case = geometry / item
        path = case / "manifest.json"
        review = json.loads(path.read_text())
        product, originals = product_input(data, review["source_id"])
        partial_support = pair_support(geometry, product.source_id) if item == "end_cap" else {}
        has_partial_baseline |= bool(partial_support)
        supplied = physical_reviews / f"{item}.json" if physical_reviews else None
        patch_vectors = reviewed_patch_vectors(data, case, supplied) if supplied and supplied.is_file() else {}
        panels, detail_panels = [], []
        for target, name in (("camera_poses", "camera_poses.png"), ("pointclouds", "surface_pointcloud.ply"),
                             ("correspondence_review", "correspondence_pairs.jpg")):
            shutil.copyfile(case / name, output / target / f"{item}{Path(name).suffix}")
        shutil.copyfile(case / "visibility_review.jpg", output / "template_review_images" / f"{item}.jpg")
        templates[item] = {"status": "BLOCKED", "validated_training_instances": 0, "heldout_instances": 0,
                           "reason": ("One reviewed patch does not establish an independent multi-product template"
                                      if patch_vectors else "No fully reviewed physical visibility vector"),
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
            if view in patch_vectors:
                supported, patch = patch_vectors[view]
                vectors[supported] = patch
            rois = visibility_rois(roi, vectors, i)
            rasters = {"product_roi": roi, "exclusive_roi": rois["exclusive"],
                       "shared_roi": rois["shared"], "global_shared_roi": rois["global"], "unknown_roi": rois["unknown"]}
            for name, raster in rasters.items():
                png(output / name / item / f"{view}.png", raster.astype(np.uint8) * 255)
            png(output / "shared_roi" / item / f"{view}-partially-resolved-support.png",
                (rois["shared_support"] & rois["unknown"]).astype(np.uint8) * 255)
            png(output / "visibility_confidence" / f"{item}-{view}-pattern.png", rois["pattern"].astype(np.uint8))
            visibility_confidence = (vectors != Visibility.UNKNOWN).astype(np.float32)
            registration_confidence = np.zeros_like(visibility_confidence)
            if view in partial_support:
                peer, supported = partial_support[view]
                registration_confidence[..., VIEWS.index(peer)][supported] = 1.
            if view in patch_vectors:
                supported, patch = patch_vectors[view]
                registration_confidence[supported] = patch == Visibility.VISIBLE
            np.savez_compressed(output / "visibility_confidence" / f"{item}-{view}.npz", visibility=vectors,
                                visibility_confidence=visibility_confidence,
                                registration_confidence=registration_confidence)
            rows.append({"item": item, "view": view, "source_id": product.source_id,
                         "product_roi_px": int(roi.sum()), "unknown_roi_px": int(rois["unknown"].sum()),
                         "exclusive_roi_px": int(rois["exclusive"].sum()), "shared_roi_px": int(rois["shared"].sum()),
                         "global_shared_roi_px": int(rois["global"].sum()),
                         "partially_resolved_shared_support_px": int((rois["shared_support"] & rois["unknown"]).sum()),
                         "product_roi_status": review["roi_method"], "geometry_status": assessed["state"],
                         "geometry_sha256": file_sha(path)})
            colored = color_visibility(image, roi, rois)
            panels.append((f"{view} | E {int(rois['exclusive'].sum())} / S {int(rois['shared'].sum())}", colored))
            y, x = np.nonzero(rois["shared_support"])
            detail_panels.append((f"{view} | {'shared support crop' if len(x) else 'no shared support'}",
                                  closeup(colored, np.array([[x.mean(), y.mean()]])) if len(x) else colored))
        board([panels, detail_panels] if partial_support or patch_vectors else [panels],
              output / "five_view_comparisons" / f"{item}-roi.jpg")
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
        if (geometry / name).is_file():
            shutil.copyfile(geometry / name, output / "canonical_surface_review" / name)
    write_json(output / "visibility_roi_manifest.json", {"items": items, "rows": rows,
               "verified_exclusive_instances": len({r["source_id"] for r in rows if r["exclusive_roi_px"]}),
               "verified_shared_complete_five_view_instances": len({
                   r["source_id"] for r in rows if r["shared_roi_px"] or r["global_shared_roi_px"]}),
               "partial_pair_only_regression": "end_cap S0001 C2–C4" if has_partial_baseline else None,
               "new_model_inferences": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "geometry", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--items", nargs="+", default=["eraser", "mint", "end_cap"])
    parser.add_argument("--physical-reviews", type=Path)
    args = parser.parse_args()
    run(args.data, args.geometry, args.output, args.items, args.physical_reviews)
