"""Transfer one edited anchor through a reviewed P0–P5 surface mapping."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from fiveview.anomalyany_cpu import AnomalyAnyCPU, native_region
from fiveview.diagnostics import model_identity
from fiveview.experiment import resumable_run
from fiveview.geometry import backproject, reproject
from fiveview.output import png, write_json
from fiveview.preview import TYPES, token_index
from fiveview.roi import file_sha, product_input, read_mask
from fiveview.scratch import adaptive_scratch_surface, scratch_calibration, scratch_zones
from fiveview.shared_patch import ViewState, defect_layers, surface_context
from fiveview.surface import validate_surface_edit
from fiveview.types import Camera, VIEWS
from fiveview.viewpoint import fit_surface, project_patch, sample_depth, transport_layers
from fiveview.visibility import Visibility, dataset_eligible, product_label, raster_label
from scripts.viewpoint_validation import board, check_baseline, load_camera, read_rgb


def compare_canonical(source, anchor, target, transferred, mapping):
    y, x = np.nonzero(mapping[..., 0] >= 0)
    xt, yt = mapping[y, x].T
    count = np.zeros(source.shape[:2], dtype=np.int32)
    summed = np.zeros(source.shape, dtype=np.float32)
    np.add.at(summed, (yt, xt), transferred[y, x].astype(np.float32) - target[y, x])
    np.add.at(count, (yt, xt), 1)
    covered = count > 0
    projected = np.zeros_like(summed)
    projected[covered] = summed[covered] / count[covered, None]
    delta = anchor.astype(np.float32) - source
    a, b = delta[covered], projected[covered]
    strong_a = np.max(np.abs(a), axis=1) >= 8
    strong_b = np.max(np.abs(b), axis=1) >= 8
    overlap = (strong_a | strong_b).sum()
    canonical = np.rint(np.clip(source.astype(float) + projected, 0, 255)).astype(np.uint8)
    return canonical, {"canonical_sample_pixels": int(covered.sum()),
                       "strong_residual_iou_at_8": float((strong_a & strong_b).sum() / overlap) if overlap else None,
                       "canonical_rgb_mae": float(np.mean(np.abs(a - b))) if len(a) else None}


def crop_board(rows, path):
    cropped = []
    for label, image, mask in rows:
        y, x = np.nonzero(mask)
        if len(x):
            cx, cy = int(np.mean(x)), int(np.mean(y))
            left = int(np.clip(cx - 56, 0, max(0, image.shape[1] - 112)))
            top = int(np.clip(cy - 56, 0, max(0, image.shape[0] - 112)))
            image = image[top:top + 112, left:left + 112]
            with Image.fromarray(image) as original:
                image = np.asarray(original.resize((280, 280), Image.Resampling.NEAREST))
        cropped.append((label, image))
    board([cropped], path)


def historical_pair(args):
    baseline = args.baseline
    check_baseline(baseline, args.output)
    archive = baseline / "endcap-restored"
    meta = json.loads((archive / "manifest.json").read_text())
    anchor_view, target_view = meta["anchor_view"], meta["target_view"]
    for view in (anchor_view, target_view):
        path = archive / f"{view}-pair-camera.npz"
        if file_sha(path) != meta["pair_camera_sha256"][view]:
            raise ValueError("Historical pair camera changed")
    camera, target_camera = (load_camera(archive / f"{v}-pair-camera.npz") for v in (anchor_view, target_view))
    target_record = next(row for row in meta["views"] if row["view"] == target_view)
    refinement = target_record["pose_refinement_outside_64px"]
    if not refinement["accepted"]:
        raise ValueError("Historical pair pose did not pass the held-out fit")
    target_camera = Camera(np.asarray(refinement["candidate_extrinsic"]), target_camera.intrinsic,
                           target_camera.depth, target_camera.confidence)
    center = np.asarray(meta["anchor_xy"])[None]
    verified_center, _ = reproject(target_camera, backproject(camera, center, sample_depth(camera, center)))
    if not np.allclose(verified_center[0], target_record["projected_xy"], atol=1e-5, rtol=0):
        raise ValueError("The camera used for transfer must reproduce the reviewed landmark")
    center_error = float(np.linalg.norm(verified_center[0] - target_record["observed_landmark_xy"]))
    source, target = (read_rgb(archive / v / "source.png") for v in (anchor_view, target_view))
    anchor = read_rgb(archive / anchor_view / "generated.png")
    existing_target = read_rgb(archive / target_view / "generated.png")
    roi1, roi2 = (read_mask(archive / v / "roi.png", source.shape[:2]) for v in (anchor_view, target_view))
    source_mask, old_target_mask = (read_mask(archive / v / "projected-mask.png", source.shape[:2])
                                    for v in (anchor_view, target_view))
    surface = fit_surface(camera, roi1, center[0], 24)
    mapping, metrics = project_patch(camera, target_camera, surface, source_mask, roi2,
                                     registered=True, locally_matched=True)
    record = {"source_id": meta["source_id"], "anchor_view": anchor_view, "target_view": target_view,
              "new_anomalyany_calls": 0, "used_archived_anchor_inference": True,
              "pair_only": True, "visibility_unknown": ["C1", "C3", "C5"],
              "surface_kind": surface.kind, "pair_projection": metrics,
              "reviewed_pair_manifest_sha256": file_sha(archive / "manifest.json"),
              "independent_landmark_error_px": center_error,
              "independent_landmark_uv": verified_center[0].tolist()}
    previous = baseline / "endcap-residual"
    if (previous / "manifest.json").is_file():
        historical = json.loads((previous / "manifest.json").read_text())
        if (historical["landmark_sha256"] != file_sha(archive / "manifest.json")
                or file_sha(previous / "V4-C.png") != historical["V4-C"]["sha256"]):
            raise ValueError("Historical refinement provenance changed")
        shutil.copyfile(previous / "comparison.jpg", args.output / "historical_affine_refinement_comparison.jpg")
        record["historical_affine_refinement"] = historical["V4-C"]
    if metrics["state"] == ViewState.VISIBLE_REGISTERED:
        final = mapping[..., 0] >= 0
        record["historical_mask_iou"] = float((final & old_target_mask).sum() / (final | old_target_mask).sum())
        transported = transport_layers(source, defect_layers(source, anchor, source_mask), target, mapping,
                                       source_roi=roi1, target_roi=roi2)
        record["direct_depth_transfer"] = validate_surface_edit(target, transported, final, roi2)
        canonical, record["canonical_transfer"] = compare_canonical(source, anchor, target, transported, mapping)
        png(args.output / "C4-direct-depth.png", transported)
        png(args.output / "C4-depth-mask.png", final.astype(np.uint8) * 255)
        np.savez_compressed(args.output / "C4-depth-map.npz", anchor_xy=mapping)
        record["pair_map_sha256"] = file_sha(args.output / "C4-depth-map.npz")
        crop_board([("C2 original", source, source_mask), ("C2 saved inference", anchor, source_mask),
                    ("C4 original", target, final), ("C4 direct 3D transfer", transported, final),
                    ("C4 historical inference", existing_target, old_target_mask)],
                   args.output / "defect_transfer_comparison.jpg")
        crop_board([("C2 original", source, source_mask), ("C2 saved inference", anchor, source_mask),
                    ("C4 transfer returned to C2", canonical, source_mask)], args.output / "canonical_surface_comparison.jpg")
    write_json(args.output / "pair-transfer-manifest.json", record)


def verified_inputs(args):
    candidate_path = args.geometry / "manifest.json"
    report = json.loads(candidate_path.read_text())
    review = json.loads(args.review.read_text())
    if report["status"] != "review_required" or report["stages"]["P5"] != "numerical_candidate":
        raise ValueError("P0–P5 did not qualify for physical review")
    if review["geometry_sha256"] != file_sha(candidate_path) or not review["reviewer"].strip():
        raise ValueError("Review does not match the geometry manifest")
    if set(review["views"]) != set(VIEWS) or [row["view"] for row in report["views"]] != list(VIEWS):
        raise ValueError("Review and geometry must cover all five views")
    allowed = {ViewState.VISIBLE_REGISTERED, ViewState.OCCLUDED_VERIFIED, ViewState.OUT_OF_VIEW_VERIFIED}
    product, images = product_input(args.data, report["source_id"])
    rois, maps = [], []
    for capture, image, row in zip(product.captures, images, report["views"], strict=True):
        observed = review["views"][capture.view]
        if (row["state"] not in allowed or row["state"] != observed["state"]
                or observed.get("roi_approved") is not True or not observed["evidence"].strip()):
            raise ValueError(f"{capture.view}: physical visibility and ROI review required")
        if file_sha(capture.image) != report["image_sha256"][capture.view]:
            raise ValueError("Source original changed")
        folder = args.geometry / capture.view
        for path, key in (("canonical-map.npz", "mapping_sha256"), ("roi.png", "roi_sha256"),
                          ("projected-mask.png", "mask_sha256")):
            if file_sha(folder / path) != row[key]:
                raise ValueError(f"{capture.view}: reviewed {path} changed")
        roi = read_mask(folder / "roi.png", image.shape[:2])
        mask = read_mask(folder / "projected-mask.png", image.shape[:2])
        with np.load(folder / "canonical-map.npz", allow_pickle=False) as cached:
            mapping = cached["anchor_xy"]
        visible = row["state"] == ViewState.VISIBLE_REGISTERED
        if (mapping.shape != (*mask.shape, 2) or not np.array_equal(mask, mapping[..., 0] >= 0)
                or mask.any() != visible or (mask & ~roi).any()):
            raise ValueError(f"{capture.view}: invalid transferred support")
        if visible:
            surface_context(image, mask, roi)
        rois.append(roi)
        maps.append(mapping)
    index = VIEWS.index(report["anchor_view"])
    source_mask = maps[index][..., 0] >= 0
    y, x = np.nonzero(source_mask)
    if not np.array_equal(maps[index][source_mask], np.c_[x, y]):
        raise ValueError("The canonical anchor map must preserve original anchor coordinates")
    vector_file = args.geometry / "canonical-visibility.npz"
    if not report.get("canonical_visibility_sha256") or file_sha(vector_file) != report["canonical_visibility_sha256"]:
        raise ValueError("Reviewed whole-mask visibility is missing or changed")
    with np.load(vector_file, allow_pickle=False) as cached:
        vectors = cached["visibility"]
    if (vectors.shape != (*source_mask.shape, len(VIEWS)) or vectors.dtype != np.uint8 or not source_mask.any()
            or not np.isin(vectors[source_mask], list(Visibility)[1:]).all()
            or np.any(vectors[~source_mask]) or not (vectors[..., index][source_mask] == Visibility.VISIBLE).all()):
        raise ValueError("The whole canonical mask needs resolved visibility in every camera")
    for view_index, (mapping, row) in enumerate(zip(maps, report["views"], strict=True)):
        refs = mapping[mapping[..., 0] >= 0]
        if (not np.issubdtype(refs.dtype, np.integer) or (refs < 0).any()
                or (refs[:, 0] >= source_mask.shape[1]).any() or (refs[:, 1] >= source_mask.shape[0]).any()
                or not source_mask[refs[:, 1], refs[:, 0]].all()):
            raise ValueError("Reviewed map leaves the shared canonical mask")
        represented = np.zeros_like(source_mask)
        represented[refs[:, 1], refs[:, 0]] = True
        visible = vectors[..., view_index] == Visibility.VISIBLE
        if not np.array_equal(visible, represented):
            raise ValueError(f"{row['view']}: target map omits or adds visible canonical support")
        if row["state"] == ViewState.OUT_OF_VIEW_VERIFIED and not (
                vectors[..., view_index][source_mask] == Visibility.OUT_OF_VIEW_VERIFIED).all():
            raise ValueError(f"{row['view']}: out-of-view state disagrees with canonical evidence")
        if row["state"] == ViewState.OCCLUDED_VERIFIED and not (
                vectors[..., view_index][source_mask] == Visibility.OCCLUDED_VERIFIED).any():
            raise ValueError(f"{row['view']}: occlusion state disagrees with canonical evidence")
    return report, product, images, rois, maps


def edit(editor, image, mask, prompt, normal, word, seed, guide=None, *, crop_size=128):
    x, y, x1, y1 = native_region(mask, crop_size)
    region = np.s_[y:y1, x:x1]
    result = image.copy()
    result[region] = editor.edit(image[region], mask[region], prompt=prompt, normal_prompt=normal,
                                 detailed_prompt=prompt, token_index=token_index(editor.pipeline.tokenizer, prompt, word),
                                 size=128, steps=4, seed=seed, edit_fraction=.25,
                                 guide_image=guide[region] if guide is not None else None)
    return result


@resumable_run
def generate(args):
    import torch

    torch.set_num_threads(4)
    report, product, images, rois, maps = verified_inputs(args)
    index = VIEWS.index(report["anchor_view"])
    image, mask = images[index], maps[index][..., 0] >= 0
    code = report["defect_code"]
    if code not in TYPES:
        raise ValueError(f"No existing fixed AnomalyAny prompt for {code}")
    source = args.models / "third_party/anomalyany"
    weights = args.models / "weights/stable-diffusion-v1-5"
    clip = args.models / "weights/ViT-L-14.pt"
    identity = {"geometry_sha256": file_sha(args.geometry / "manifest.json"),
                "physical_review_sha256": file_sha(args.review), "seed": args.seed,
                "model": model_identity(source, weights), "clip_sha256": file_sha(clip)}
    normal = f"a photo of a {product.item.replace('_', ' ')}"
    word = TYPES[code][1]
    prompt = f"{normal} with severe large {word}"
    guide = None
    if product.item == "eraser" and code == "HS":
        policy = report.get("eraser_hs_policy", {})
        calibration = getattr(args, "eraser_hs_calibration", None)
        if (policy.get("name") != "adaptive" or policy.get("seed") != args.seed
                or calibration is None or file_sha(calibration) != policy["calibration_sha256"]):
            raise ValueError("Eraser HS requires an E13 guide and calibration bound to the reviewed canonical mask")
        guide_path = args.geometry / policy["guide_file"]
        if file_sha(guide_path) != policy["guide_sha256"]:
            raise ValueError("E13 guide changed")
        guide = read_rgb(guide_path)
        scratch_zones(image, guide, mask)
        native_region(mask, 256)
        _, cap = scratch_calibration(json.loads(calibration.read_text())["reference"])
        if policy["luminance_cap"] != cap:
            raise ValueError("E13 luminance cap differs from calibration")
        identity["eraser_hs_policy"] = policy
    editor = None
    def model():
        nonlocal editor
        if editor is None:
            editor = AnomalyAnyCPU(source, weights, clip, variant="fp16", use_clip_loss=False,
                                   release_text_encoder=False)
        return editor

    anchor_path, state_path = args.output / "anchor.png", args.output / "anchor.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["identity"] != identity or state["sha256"] != file_sha(anchor_path):
            raise ValueError("Previously generated anchor settings or pixels differ")
        anchor = read_rgb(anchor_path)
        anchor_calls = 0
    else:
        if guide is None:
            anchor = edit(model(), image, mask, prompt, normal, word, args.seed)
        else:
            anchor = edit(model(), image, mask, prompt, normal, word, args.seed, guide=guide, crop_size=256)
            anchor, _ = adaptive_scratch_surface(image, anchor, guide, mask, luminance_cap=cap)
        validate_surface_edit(image, anchor, mask, rois[index])
        png(anchor_path, anchor)
        write_json(state_path, {"identity": identity, "sha256": file_sha(anchor_path)})
        anchor_calls = 1
    anchor_metrics = validate_surface_edit(image, anchor, mask, rois[index])
    layers = defect_layers(image, anchor, mask)
    np.savez_compressed(args.output / "canonical-layers.npz", **layers)
    rows, direct_panels, refined_panels, canonical_panels = [], [], [], []
    source_panels = []
    for i, (view, target, roi, mapping) in enumerate(zip(VIEWS, images, rois, maps, strict=True)):
        target_mask = mapping[..., 0] >= 0
        geometry_view = report["views"][i]
        row = {"view": view, "visibility": geometry_view["state"], "refinement_calls": 0,
               "registration": geometry_view.get("registration_pass", i == index),
               "local_surface_match": geometry_view.get("local_match_pass", i == index)}
        source_panels.append((f"{view} original", target))
        canonical = image
        if i == index:
            direct = refined = canonical = anchor
            row.update(method="single_anchor_inference", **anchor_metrics)
        elif target_mask.any():
            direct = transport_layers(image, layers, target, mapping, source_roi=rois[index], target_roi=roi)
            row.update(method="direct_surface_transfer", **validate_surface_edit(target, direct, target_mask, roi))
            canonical, comparison = compare_canonical(image, anchor, target, direct, mapping)
            row["direct_canonical"] = comparison
            refined = direct
            if args.refine:
                proposed = edit(model(), target, target_mask, prompt, normal, word, args.seed, guide=direct)
                row["refinement_calls"] = 1
                png(args.output / view / "refinement-candidate.png", proposed)
                try:
                    row["refinement"] = validate_surface_edit(target, proposed, target_mask, roi)
                except ValueError as error:
                    row.update(refinement_retained=False, refinement_rejection=str(error))
                else:
                    _, measured = compare_canonical(image, anchor, target, proposed, mapping)
                    overlap = measured["strong_residual_iou_at_8"]
                    direct_overlap = comparison["strong_residual_iou_at_8"]
                    keep = overlap is not None and direct_overlap is not None and overlap >= .9 * direct_overlap
                    row.update(refinement_canonical=measured, refinement_retained=keep)
                    refined = proposed if keep else direct
        else:
            direct = refined = target
            row.update(method="geometrically_invisible", changed_pixels=0)
        png(args.output / view / "direct.png", direct)
        png(args.output / view / "selected.png", refined)
        png(args.output / view / "mask.png", target_mask.astype(np.uint8) * 255)
        label = raster_label(target, refined, target_mask, row["visibility"], verified=True)
        row.update(label=label, mask_path=f"{view}/mask.png", image_path=f"{view}/selected.png",
                   image_sha256=file_sha(args.output / view / "selected.png"),
                   mask_sha256=file_sha(args.output / view / "mask.png"))
        direct_panels.append((f"{view} {row['method']}", direct))
        refined_panels.append((f"{view} selected", refined))
        canonical_panels.append((f"{view} in canonical view", canonical))
        rows.append(row)
    board([source_panels, direct_panels, refined_panels], args.output / "defect_transfer_comparison.jpg")
    board([canonical_panels], args.output / "canonical_surface_comparison.jpg")
    labels = {row["view"]: row["label"] for row in rows}
    manifest = {"source_id": product.source_id, "category": product.item,
                "product_id": getattr(product, "split_key", product.source_id),
                "defect_id": identity["geometry_sha256"], "defect_type": code, "reference_view": VIEWS[index],
                "canonical_surface_location": report.get("canonical_patch"),
                "visibility_vector": [row["visibility"] for row in rows], "product_label": product_label(labels),
                "per_view_label": labels, "registration_status": {row["view"]: row["registration"] for row in rows},
                "generation_method": "anchor_model_and_3d_residual_with_optional_refinement" if args.refine
                                     else "anchor_model_and_3d_residual",
                "roi_template_version": report.get("roi_template_version"), "seed": args.seed,
                "model_checkpoint": identity["model"], "anchor_model_calls": anchor_calls,
                "refinement_model_calls": sum(row["refinement_calls"] for row in rows), "views": rows,
                "visible_views": sum(row["label"] == "NG" for row in rows),
                "dataset_export_approved": dataset_eligible(labels, physical_review=True, split_verified=False),
                "validation_status": "validated_images_pending_dataset_split" if "UNKNOWN" not in labels.values()
                                     else "unresolved_view",
                "identity": identity}
    write_json(args.output / "manifest.json", manifest)
    (args.output / "generation_manifest.jsonl").write_text(json.dumps(manifest) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "data", "models", "baseline", "geometry", "review"):
        parser.add_argument(f"--{name}", type=Path, required=name == "output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--eraser-hs-calibration", type=Path)
    args = parser.parse_args()
    if args.baseline:
        args.output.mkdir(parents=True, exist_ok=True)
        historical_pair(args)
    elif None in (args.data, args.models, args.geometry, args.review):
        parser.error("Provide data, models, geometry and the physical review")
    else:
        generate(args)
