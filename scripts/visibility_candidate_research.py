"""Rank observed NG locations, compare NG→normal transfer, and test local geometry."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from fiveview.auto_surface import surface_features, unique_matches
from fiveview.candidate_roi import around, assess_transfer, compare_transfers, detached_split, homography_fit
from fiveview.experiment import resumable_run
from fiveview.models import MASt3RMatching
from fiveview.output import png, write_json
from fiveview.registration import roi_matches, within
from fiveview.roi import file_sha, product_input, read_mask
from fiveview.types import Correspondence, VIEWS
from scripts.realiad_visibility_audit import draw_grid, write_csv
from scripts.viewpoint_transfer import historical_pair
from scripts.viewpoint_validation import (
    BASELINE_SOURCE, board, cache_for_case, closeup, diagnostic_roi, read_rgb, run_case,
)

ITEMS = ("eraser", "mint", "end_cap", "audiojack", "woodstick", "usb_adaptor", "mounts")
PALETTE = {
    "EXCLUSIVE": (42, 115, 239),
    "SHARED": (243, 206, 49),
    "PARTIAL_SHARED_EVIDENCE": (255, 132, 38),
    "UNKNOWN": (146, 151, 158),
    "FAILED": (228, 63, 48),
}


def observations(path, reference):
    groups = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["annotation_status"] == "NG_ANNOTATED" and row["view_id"] == reference:
                groups[row["category"], row["defect_type"]].append(row)
    return groups


def peaks(rows, limit=2):
    points = np.array([[float(r["center_x"])/int(r["width"]), float(r["center_y"])/int(r["height"])]
                       for r in rows])
    counts, _, _ = np.histogram2d(points[:, 1], points[:, 0], bins=32, range=((0, 1), (0, 1)))
    chosen = []
    pending = np.ones(len(points), bool)
    # A 7.5%-of-image neighborhood provides support, while suppressing overlapping proposals.
    for _ in range(limit):
        if not pending.any():
            break
        smooth = cv2.GaussianBlur(counts, (0, 0), 1.3)
        y, x = np.unravel_index(smooth.argmax(), smooth.shape)
        if smooth[y, x] <= 0:
            break
        center = np.array([(x+.5)/32, (y+.5)/32])
        dist = np.linalg.norm(points-center, axis=1)
        indices = np.flatnonzero(pending & (dist <= .075))
        if not len(indices):
            break
        order = sorted(indices, key=lambda i: (dist[i], abs(int(rows[i]["mask_pixels"])-400), rows[i]["capture_id"]))
        chosen.append((len(indices), rows[order[0]], center, [rows[i] for i in order[1:13]]))
        pending[dist <= .11] = False
        remaining = points[pending]
        counts, _, _ = np.histogram2d(remaining[:, 1], remaining[:, 0], bins=32, range=((0,1),(0,1)))
    return chosen


def source_patch(data, row):
    src_path, mask_path = ((data / row[k]).resolve() for k in ("image_path", "mask_path"))
    if not all(p.is_relative_to(data.resolve()) for p in (src_path, mask_path)):
        raise ValueError("Candidate source escapes declared data")
    ng = read_rgb(src_path)
    raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if raw_mask is None or raw_mask.ndim != 2 or raw_mask.shape != ng.shape[:2]:
        raise ValueError(f"Candidate mask no longer matches image: {row['capture_id']}")
    defects = raw_mask > 0
    if int(defects.sum()) != int(row["mask_pixels"]):
        raise ValueError(f"Candidate mask area changed: {row['capture_id']}")
    ng_roi = diagnostic_roi(ng)
    y, x = np.ogrid[:defects.shape[0], :defects.shape[1]]
    xc, yc = float(row["center_x"]), float(row["center_y"])
    patch = defects & ((x-xc)**2 + (y-yc)**2 <= 52**2)
    cy, cx = np.nonzero(patch)
    distance = distance_transform_edt(ng_roi)[cy, cx].min() if len(cx) else None
    return src_path, ng, defects, ng_roi, patch, distance


def colored(image, support, status):
    result = image.copy()
    result[support] = np.rint(.47 * result[support] + .53 * np.asarray(PALETTE[status])).astype(np.uint8)
    return result


def clean_matches(pairs, ng_roi, roi, defect):
    matches = roi_matches(pairs, ng_roi, roi)
    # Defective RGB is excluded from the registration point sets.
    excluded = cv2.dilate(defect.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
    keep = within(~excluded, matches.first_xy)
    return Correspondence(matches.first_xy[keep], matches.second_xy[keep])


def review_images(out, candidate, images, geometry_case, states):
    panels = []
    review = out / "five_view_review" / candidate
    review.mkdir(parents=True, exist_ok=True)
    for view, image in zip(VIEWS, images, strict=True):
        png(review / f"{view}-original.png", image)
        path = geometry_case / view / "projected-mask.png" if geometry_case else None
        if path and path.is_file():
            support = read_mask(path, image.shape[:2])
            visual = colored(image, support, "UNKNOWN") if support.any() else image
            proposed = geometry_case / view / "diagnostic-forward-mask.png"
            if proposed.is_file() and not support.any():
                raw = read_mask(proposed, image.shape[:2])
                visual = colored(image, raw, "FAILED" if states[view]["registration"] == "REGISTRATION_FAILED"
                                 else "UNKNOWN")
        else:
            visual = image
        png(review / f"{view}-overlay.png", visual)
        panels.append((f"{view} | {states[view]['visibility']} | {states[view]['registration']}", visual))
    board([panels], review / "comparison.jpg")
    return review


def state_vector(report):
    def state(row):
        state = row["state"]
        visibility = {"VISIBLE_REGISTERED": "VISIBLE", "OCCLUDED_VERIFIED": "OCCLUDED_VERIFIED",
                      "OUT_OF_VIEW_VERIFIED": "OUT_OF_VIEW_VERIFIED"}.get(state, "UNKNOWN")
        if visibility == "VISIBLE":
            registration = "REGISTERED"
        elif state == "VISIBLE_REGISTRATION_FAILED" or row.get("registration_pass") is False:
            registration = "REGISTRATION_FAILED"
        elif visibility in {"OCCLUDED_VERIFIED", "OUT_OF_VIEW_VERIFIED"}:
            registration = "NOT_REQUIRED"
        else:
            registration = "UNKNOWN"
        counts = {name: row.get(name) for name in ("visible_samples", "occluded_samples", "out_of_view_samples", "unknown_samples")}
        return {"visibility": visibility, "registration": registration, "evidence_scope": "automatic numerical evidence",
                "depth_counts": counts}
    available = {row["view"]: state(row) for row in report.get("views", [])}
    return {view: available.get(view, {"visibility": "UNKNOWN", "registration": "UNKNOWN",
                                      "evidence_scope": "upstream transfer or reconstruction blocked"}) for view in VIEWS}


def baseline_review(out, data, cache, baseline, pair, historical, geometry_rows):
    """Diagnose the reviewed pair's physical patch with the unmodified five-camera gate."""
    product, images = product_input(data, pair["source_id"])
    anchor, target = pair["anchor_view"], pair["target_view"]
    mask0 = read_mask(baseline / "endcap-restored" / anchor / "projected-mask.png",
                      images[VIEWS.index(anchor)].shape[:2])
    local = out / "local_surface_reconstruction" / "endcap-historical-patch"
    local.mkdir(exist_ok=True)
    result = run_case(local, product, images, baseline, historical["defect_code"], model_cache=cache / "end_cap",
                      reference=anchor, mask_override=mask0)
    write_json(local / "manifest.json", result)
    for row in result.get("views", []):
        geometry_rows.append({"candidate_id": "endcap-historical-patch", "method": "VGGT_depth_and_local_surface", **row})
    if result.get("surface", {}).get("kind") == "plane" and result.get("views"):
        geometry_rows.extend(local_plane_comparison("endcap-historical-patch", local, product, images, baseline,
                                                     cache / "end_cap", anchor, np.array(historical["anchor_xy"]), mask0))
    states = state_vector({})
    for view in (anchor, target):
        states[view] = {"visibility": "VISIBLE", "registration": "REGISTERED",
                        "evidence_scope": "historical independently reviewed C2–C4 pair only"}
    folder = review_images(out, "endcap-historical-patch", images, None, states)
    with np.load(out / "partial_shared_evidence" / "C4-depth-map.npz", allow_pickle=False) as array:
        mapping = array["anchor_xy"]
    present = mapping[..., 0] >= 0
    x, y = mapping[present].T
    support = np.zeros_like(mask0)
    support[y, x] = True
    panels, details = [], []
    for view, image in zip(VIEWS, images, strict=True):
        if view in (anchor, target):
            region = support if view == anchor else present
            view_image = colored(image, region, "PARTIAL_SHARED_EVIDENCE")
            png(out / "partial_shared_evidence" / f"{view}-pair-support.png", region.astype(np.uint8)*255)
            y, x = np.nonzero(region)
            details.append((f"{view} | historical support close-up", closeup(view_image, np.array([[x.mean(), y.mean()]]))))
        else:
            view_image = colored(image, diagnostic_roi(image), "UNKNOWN")
            details.append((f"{view} | UNKNOWN", view_image))
        png(folder / f"{view}-overlay.png", view_image)
        panels.append((f"{view} | {states[view]['visibility']} | {states[view]['registration']}", view_image))
    board([panels, details], folder / "comparison.jpg")
    entry = {"candidate_id": "endcap-historical-patch", "source_id": product.source_id,
             "reference_view": anchor, "status": "REVIEW_REQUIRED",
             "reason": "Independently reviewed C2–C4 pair only; C1/C3/C5 need new evidence",
             "views": states, "image_sha256": {c.view: file_sha(c.image) for c in product.captures},
             "candidate_geometry_sha256": file_sha(local / "manifest.json"),
             "review_image_directory": str(folder.relative_to(out)),
             "image_sizes": {v: list(im.shape[:2][::-1]) for v, im in zip(VIEWS, images, strict=True)}}
    write_json(out / "visibility_evidence" / "endcap-historical-patch.json", entry)
    return entry


def local_plane_comparison(candidate, case, product, images, baseline, cache, reference, center, mask):
    _, pairs, _ = cache_for_case(cache, product, baseline, reference)
    anchor = VIEWS.index(reference)
    rows = []
    for view, pairs in pairs.items():
        i = VIEWS.index(view)
        roi = read_mask(case / view / "roi.png", images[i].shape[:2])
        roi0 = read_mask(case / reference / "roi.png", images[anchor].shape[:2])
        independent = roi_matches(unique_matches(surface_features(images[anchor]), surface_features(images[i])),
                                  roi0, roi)
        _, holdout = detached_split(independent)
        train, _ = detached_split(roi_matches(pairs, roi0, roi))
        fit = homography_fit(around(train, center, 150))
        _, proof = assess_transfer(fit, mask, roi, holdout, center)
        rows.append({"candidate_id": candidate, "view": view, "method": "local_homography_heldout_sift", **proof})
    return rows


@resumable_run
def run(args):
    import torch

    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    out = args.output
    for dirname in ("candidate_location_heatmaps", "normal_ng_alignment", "local_surface_reconstruction",
                    "independent_landmarks", "visibility_evidence", "exclusive_roi", "shared_roi",
                    "partial_shared_evidence", "unknown_roi", "five_view_review", "actual_generation"):
        (out / dirname).mkdir(exist_ok=True)
    ranked, alignment, geometry_rows, pending = [], [], [], []
    grouped = observations(args.manifest, args.reference)
    matcher = None
    new_dense_pairs = reused_dense_pairs = 0
    for item in args.items:
        cache = args.cache / item
        cached = json.loads((cache / "manifest.json").read_text())
        product, images = product_input(args.data, cached["source_id"])
        reference = VIEWS.index(args.reference)
        normal = images[reference]
        reviewed = product.source_id == BASELINE_SOURCE and args.baseline is not None
        roi = read_mask(args.baseline / "endcap-restored" / args.reference / "roi.png", normal.shape[:2]) if reviewed else diagnostic_roi(normal)
        destination_features = surface_features(normal)
        candidates = []
        files = sorted((key, rows) for key, rows in grouped.items() if key[0] == item and len(rows) >= 4)
        for (_, code), rows in files:
            counts = np.zeros((48, 48), np.float32)
            for row in rows:
                counts[int(float(row["center_y"])*48/int(row["height"])),
                       int(float(row["center_x"])*48/int(row["width"]))] += 1
            draw_grid({(args.reference, "center"): counts},
                      out / "candidate_location_heatmaps" / f"{item}-{code}.png", kinds=("center",))
            for support, row, peak, alternatives in peaks(rows, args.per_item):
                frequency = support / len(rows)
                # Scores prioritize repeatable observations, not physical feasibility.
                score = .65 * min(support / 30, 1.) + .35 * frequency
                candidates.append((score, support, frequency, row, peak, alternatives))
        selected = sorted(candidates, key=lambda row: (-row[0], -row[1], row[3]["capture_id"]))[:args.per_item]
        for idx, (score, support, frequency, row, peak, alternatives) in enumerate(selected, start=1):
            name = f"{item}-{idx:02}"
            selected_capture = row["capture_id"]
            selected_patch = source_patch(args.data, row)
            if args.interior_replica:
                for alternative in alternatives:
                    replica = source_patch(args.data, alternative)
                    if replica[-1] is not None and replica[-1] >= 8 and replica[-2].sum() >= 8:
                        row, selected_patch = alternative, replica
                        break
            print(name, row["capture_id"], flush=True)
            defect = row["defect_type"]
            src_path, ng, defect_mask, ng_roi, patch, distance = selected_patch
            cy, cx = np.nonzero(patch)
            rating = {"candidate_id": name, "category": item, "defect_type": defect, "reference_view": args.reference,
                      "source_capture": row["capture_id"], "candidate_roi": ([int(cx.min()), int(cy.min()), int(cx.max())+1, int(cy.max())+1] if len(cx) else None),
                      "first_ranked_capture": selected_capture, "interior_replica": row["capture_id"] != selected_capture,
                      "support_count": support, "defect_frequency": frequency, "candidate_area": int(patch.sum()),
                      "distance_to_product_boundary": distance, "boundary_basis": "unreviewed NG silhouette",
                      "local_surface_type": "UNKNOWN", "registration_difficulty": "not_evaluated",
                      "visibility_status": "UNKNOWN", "candidate_score": score, "peak_normalized_xy": peak.tolist()}
            align_root = out / "normal_ng_alignment" / name
            align_root.mkdir(exist_ok=True)
            geometry_case = None
            result = {"status": "blocked", "reason": "NG patch outside candidate product support or empty"}
            if patch.sum() >= 8 and not (patch & ~ng_roi).any():
                sparse = clean_matches(unique_matches(surface_features(ng), destination_features), ng_roi, roi, defect_mask)
                dense = None
                if args.models is not None:
                    match_path = align_root / "mast3r.npz"
                    identity_path = align_root / "mast3r.json"
                    identity = {"ng_sha256": file_sha(src_path), "normal_sha256": file_sha(product.captures[reference].image),
                                "model_sha256": args.mast_identity, "size": 256}
                    if match_path.is_file() and identity_path.is_file():
                        saved = json.loads(identity_path.read_text())
                        if saved != {**identity, "artifact_sha256": file_sha(match_path)}:
                            raise ValueError(f"{name}: dense match cache identity changed")
                        with np.load(match_path, allow_pickle=False) as m:
                            observed = Correspondence(m["first"], m["second"])
                        reused_dense_pairs += 1
                    else:
                        if matcher is None:
                            matcher = MASt3RMatching(args.models / "third_party/mast3r", args.models / "weights/mast3r", 256)
                        observed = matcher.match(ng, normal)
                        new_dense_pairs += 1
                        np.savez_compressed(match_path, first=observed.first_xy, second=observed.second_xy)
                        write_json(identity_path, {**identity, "artifact_sha256": file_sha(match_path)})
                    dense = clean_matches(observed, ng_roi, roi, defect_mask)
                compared = compare_transfers(ng, normal, ng_roi, roi, patch, defect_mask, sparse, dense)
                best = sorted(((k, m, v) for k, (m, v) in compared.items() if v["screen_pass"]),
                              key=lambda r: (r[2]["local_p90_px"], r[2]["heldout_p90_px"]))
                alignment_panels = []
                for method, (moved, metrics) in compared.items():
                    alignment.append({"candidate_id": name, "method": method, **metrics})
                    alignment_panels.append((f"{method} | {'screened' if metrics['screen_pass'] else 'failed'}",
                                             colored(normal, moved, "UNKNOWN" if metrics["screen_pass"] else "FAILED")))
                write_json(align_root / "metrics.json", {k:v for k, (_,v) in compared.items()})
                board([[("NG annotated local patch", colored(ng, patch, "UNKNOWN")), ("normal original", normal),
                         *alignment_panels[:3]], alignment_panels[3:]], align_root / "comparison.jpg")
                rating["registration_difficulty"] = f"{len(sparse.first_xy)} reciprocal non-defect SIFT matches"
                result["reason"] = "all NG→normal methods failed candidate transfer screening"
                if best:
                    method, moved, _ = best[0]
                    ny, nx = np.nonzero(moved)
                    center = np.array([nx.mean(), ny.mean()])
                    png(align_root / "screened-transfer-mask.png", moved.astype(np.uint8) * 255)
                    rating["screened_transfer"] = method
                    geometry_case = out / "local_surface_reconstruction" / name
                    geometry_case.mkdir(exist_ok=True)
                    selected_calibration = args.calibration if item == "eraser" and defect == "HS" else None
                    result = run_case(geometry_case, product, images, args.baseline, defect, center,
                                      model_cache=cache, calibration=selected_calibration, reference=args.reference,
                                      mask_override=None if selected_calibration is not None else moved)
                    rating["local_surface_type"] = result.get("surface", {}).get("kind", "UNKNOWN")
                    if result.get("surface", {}).get("kind") == "plane" and result.get("views"):
                        evaluated_mask = read_mask(geometry_case / "canonical-mask.png", normal.shape[:2])
                        geometry_rows.extend(local_plane_comparison(name, geometry_case, product, images, args.baseline,
                                                                     cache, args.reference, center, evaluated_mask))
                    write_json(geometry_case / "manifest.json", result)
            states = state_vector(result)
            for view in result.get("views", []):
                geometry_rows.append({"candidate_id": name, "method": "VGGT_depth_and_local_surface", **view})
            status = "REVIEW_REQUIRED" if result.get("status") == "review_required" else "BLOCKED"
            rating["visibility_status"] = status
            rating["failure_reason"] = result.get("reason")
            ranked.append(rating)
            review = review_images(out, name, images, geometry_case, states)
            entry = {"candidate_id": name, "source_id": product.source_id, "reference_view": args.reference,
                     "status": status, "review_status": "REVIEW_REQUIRED" if geometry_case else "UPSTREAM_BLOCKED",
                     "reason": result.get("reason"), "views": states,
                     "image_sha256": {c.view: file_sha(c.image) for c in product.captures},
                     "candidate_geometry_sha256": file_sha(geometry_case / "manifest.json") if geometry_case else None,
                     "review_image_directory": str(review.relative_to(out)),
                     "image_sizes": {v: list(image.shape[:2][::-1]) for v, image in zip(VIEWS, images, strict=True)}}
            pending.append(entry)
            write_json(out / "visibility_evidence" / f"{name}.json", entry)
        del images
    if args.baseline:
        regression = out / "partial_shared_evidence"
        historical_pair(SimpleNamespace(baseline=args.baseline, output=regression))
        pair = json.loads((regression / "pair-transfer-manifest.json").read_text())
        if (pair["pair_projection"]["area_px"] != 748 or pair["direct_depth_transfer"]["changed_pixels"] != 676):
            raise ValueError("Historical end_cap regression changed")
        archive = args.baseline / "endcap-restored" / "manifest.json"
        historical = json.loads(archive.read_text())
        target = next(row for row in historical["views"] if row["view"] == historical["target_view"])
        write_json(out / "independent_landmarks" / "historical_end_cap.json",
                   {"source_id": historical["source_id"], "kind": "pre-existing reviewed two-view regression",
                    "archive_sha256": file_sha(archive), "fit_excluded_radius_px": 64,
                    "landmarks": {historical["anchor_view"]: historical["anchor_xy"],
                                  historical["target_view"]: target["observed_landmark_xy"]},
                    "reprojection_error_px": pair["independent_landmark_error_px"],
                    "other_views_unknown": pair["visibility_unknown"]})
        pending.append(baseline_review(out, args.data, args.cache, args.baseline, pair, historical, geometry_rows))
    write_csv(out / "candidate_roi_ranking.csv", ranked)
    write_csv(out / "normal_ng_alignment" / "methods.csv", alignment)
    write_csv(out / "geometry_metrics.csv", geometry_rows)
    write_json(out / "human_review_required.json", {"proposals": pending, "automatic_landmarks_are_human_reviewed": False})
    summary = {"categories": len({r["category"] for r in ranked}), "candidates": len(ranked),
               "transferred": sum(bool(r.get("screened_transfer")) for r in ranked),
               "geometry_numerically_ready": sum(r["status"] == "REVIEW_REQUIRED" and
                                                 r["candidate_id"] != "endcap-historical-patch" for r in pending),
               "exclusive_rois": 0, "shared_rois": 0, "partial_shared_regression": int(args.baseline is not None),
               "unknown_candidates": len(ranked), "new_anomalyany_calls": 0, "new_real_images": 0,
               "approved_dataset_packages": 0, "new_mast3r_pairs": new_dense_pairs, "reused_mast3r_pairs": reused_dense_pairs,
               "input_manifest_sha256": file_sha(args.manifest), "mast3r_checkpoint_sha256": args.mast_identity}
    write_json(out / "dataset_validation.json", summary)
    with (out / "generation_manifest.jsonl").open("w", encoding="utf-8") as stream:
        for entry in pending:
            stream.write(json.dumps({"candidate_id": entry["candidate_id"], "status": "NOT_GENERATED",
                                     "reason": entry["reason"], "anomalyany_calls": 0}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "manifest", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("models", "baseline", "calibration"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--items", nargs="+", default=ITEMS)
    parser.add_argument("--reference", choices=VIEWS, default="C2")
    parser.add_argument("--per-item", type=int, default=2)
    parser.add_argument("--interior-replica", action="store_true",
                        help="Try a different mask from the same NG hotspot with ≥8 px diagnostic silhouette clearance")
    args = parser.parse_args()
    if args.per_item < 1:
        parser.error("--per-item must be positive")
    args.mast_identity = file_sha(args.models / "weights/mast3r/model.safetensors") if args.models else None
    run(args)
