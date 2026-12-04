"""Run P0–P5 on real images and publish reviewable original-pixel evidence."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from fiveview.auto_surface import surface_features, unique_matches
from fiveview.data import load_product
from fiveview.diagnostics import validate_cameras
from fiveview.geometry import backproject, registration_samples, valid_depth
from fiveview.output import png, write_json
from fiveview.registration import refine_pose, roi_matches, within
from fiveview.roi import file_sha, overlay, read_mask
from fiveview.scratch import narrow_scratch_guide, scratch_calibration
from fiveview.shared_patch import ViewState
from fiveview.surface import validate_surface_edit
from fiveview.types import Camera, Correspondence, VIEWS
from fiveview.visibility import Visibility
from fiveview.viewpoint import (
    MIN_CONFIDENCE, camera_pose, defect_shape, fit_surface, forward_samples, project_patch,
)
from scripts.viewpoint_models import ANCHOR, case_manifest

BASELINE_SOURCE = "end_cap/OK/S0001/20231009173002"
COLORS = [(235, 69, 57), (226, 143, 18), (46, 153, 87), (43, 122, 205), (149, 76, 199)]
ABSENT = {ViewState.OCCLUDED_VERIFIED, ViewState.OUT_OF_VIEW_VERIFIED}


def board(rows, path, *, size=280):
    canvas = Image.new("RGB", (size * 5, (size + 26) * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for row, panels in enumerate(rows):
        for column, (label, raster) in enumerate(panels):
            y = row * (size + 26)
            x = column * size
            draw.text((x + 5, y + 6), label, fill="black")
            thumbnail = Image.fromarray(raster)
            thumbnail.thumbnail((size, size), Image.Resampling.LANCZOS)
            canvas.paste(thumbnail, (x + (size - thumbnail.width) // 2, y + 26))
    canvas.save(path, quality=94)


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def load_camera(path):
    with np.load(path, allow_pickle=False) as data:
        return Camera(data["extrinsic"], data["intrinsic"], data["depth"], data["confidence"])


def load_matches(path):
    with np.load(path, allow_pickle=False) as data:
        return Correspondence(data["first_xy"], data["second_xy"])


def check_baseline(root, output):
    cache = root / "endcap-restored"
    record = json.loads((cache / "manifest.json").read_text())
    results = {}
    for row in record["views"]:
        view = row["view"]
        if view not in ("C2", "C4"):
            continue
        folder = cache / view
        generated = folder / "generated.png"
        if file_sha(generated) != row["generated_sha256"]:
            raise ValueError(f"Historical {view} result changed")
        for name in ("roi", "projected-mask"):
            if file_sha(folder / f"{name}.png") != row["input_artifact_sha256"][name]:
                raise ValueError(f"Historical {view} {name} changed")
        source, result = read_rgb(folder / "source.png"), read_rgb(generated)
        roi = read_mask(folder / "roi.png", source.shape[:2])
        mask = read_mask(folder / "projected-mask.png", source.shape[:2])
        measured = validate_surface_edit(source, result, mask, roi)
        if measured["changed_pixels"] != {"C2": 796, "C4": 781}[view]:
            raise ValueError(f"Historical {view} pixel count changed")
        results[view] = {**measured, "sha256": row["generated_sha256"]}
    dest = output / "endcap-c2-c4-regression"
    dest.mkdir(exist_ok=True)
    shutil.copyfile(cache / "comparison.jpg", dest / "comparison.jpg")
    result = {"source_id": record["source_id"], "cached_historical_inference": True,
              "new_inferences": 0, "visibility_unknown": ["C1", "C3", "C5"], "views": results}
    write_json(dest / "manifest.json", result)
    return result


def diagnostic_roi(image):
    border = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
    delta = np.max(np.abs(image.astype(float) - np.median(border, axis=0)), axis=-1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((delta > 30).astype(np.uint8))
    if n < 2:
        return np.zeros(image.shape[:2], bool)
    roi = labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return cv2.erode(roi.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)


def cache_for_case(case, product, baseline, anchor):
    cameras, pairs, provenance = {}, {}, {}
    for phase in ("geometry", "match"):
        path = case / "models" / f"{phase}.json"
        if not path.is_file():
            continue
        state = json.loads(path.read_text())
        expected = {c.view: file_sha(c.image) for c in product.captures}
        if state["identity"]["source_id"] != product.source_id or state["identity"]["input_sha256"] != expected:
            raise ValueError(f"{product.item}: model observations belong to another source")
        if phase == "match" and state["identity"]["anchor"] != anchor:
            raise ValueError(f"{product.item}: MASt3R pairs were built for another reference view")
        provenance[phase] = {"manifest_sha256": file_sha(path), "model": state["identity"]["model"]}
        for view, record in state["artifacts"].items():
            raster = path.parent / record["file"]
            if file_sha(raster) != record["sha256"]:
                raise ValueError(f"{product.item} {view}: model observation hash mismatch")
            if phase == "geometry":
                cameras[view] = load_camera(raster)
            else:
                pairs[view] = load_matches(raster)
    if product.source_id == BASELINE_SOURCE and baseline:
        register = baseline / "endcap-s0001/register"
        probe = json.loads((register / "probe.json").read_text())
        if {r["view"]: r["image_sha256"] for r in probe["inputs"]} != {
                c.view: file_sha(c.image) for c in product.captures}:
            raise ValueError("Baseline original images changed")
        for view in VIEWS:
            if view not in cameras:
                cameras[view] = load_camera(register / f"{view}-geometry.npz")
            if anchor == ANCHOR and view != anchor and view not in pairs:
                pairs[view] = load_matches(register / f"{anchor}-{view}-matches.npz")
        provenance["archived_five_view_geometry"] = {
            "manifest_sha256": file_sha(register / "probe.json"), "models": probe["models"],
        }
    return cameras, pairs, provenance


def p0(case, cameras, images, rois):
    xyz, rgb = [], []
    for view, image, roi in zip(VIEWS, images, rois, strict=True):
        camera = cameras[view]
        y, x = np.nonzero(roi[::7, ::7])
        y, x = y * 7, x * 7
        depth = camera.depth[y, x]
        keep = valid_depth(depth, camera.confidence[y, x], MIN_CONFIDENCE)
        y, x = y[keep], x[keep]
        xyz.append(backproject(camera, np.c_[x, y], depth[keep]))
        rgb.append(image[y, x])
    points, colors = np.concatenate(xyz), np.concatenate(rgb)
    if not len(points):
        raise ValueError("No foreground points with confident depth")
    vertices = np.column_stack((points, colors))
    with (case / "surface_pointcloud.ply").open("w") as stream:
        stream.write(f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n")
        stream.write("property float x\nproperty float y\nproperty float z\n")
        stream.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        np.savetxt(stream, vertices, fmt=("%.7g", "%.7g", "%.7g", "%d", "%d", "%d"))
    poses = {view: camera_pose(camera) for view, camera in cameras.items()}
    centers = np.array([poses[view][0] for view in VIEWS])
    ends = np.array([poses[view][0] + poses[view][1] * .18 * np.linalg.norm(np.ptp(centers, axis=0))
                     for view in VIEWS])
    canvas = Image.new("RGB", (1500, 510), "white")
    draw = ImageDraw.Draw(canvas)
    for panel, dims in enumerate(((0, 1), (0, 2), (1, 2))):
        joined = np.vstack((points[:, dims], centers[:, dims], ends[:, dims]))
        low = np.min(joined, axis=0)
        scale = max(np.ptp(joined, axis=0).max(), 1e-9)
        def plot(xy):
            return (xy - low) / scale * 440 + np.array([panel * 500 + 32, 47])
        draw.text((panel * 500 + 20, 15), f"World {'XYZ'[dims[0]]} / {'XYZ'[dims[1]]} | VGGT relative scale", fill="black")
        for xy, color in zip(plot(points[:, dims]).round().astype(int), colors, strict=True):
            draw.point(tuple(xy), fill=tuple(color))
        for index, (start, end) in enumerate(zip(plot(centers[:, dims]), plot(ends[:, dims]), strict=True)):
            color = COLORS[index]
            draw.line([tuple(start), tuple(end)], fill=color, width=3)
            draw.ellipse((start[0]-4, start[1]-4, start[0]+4, start[1]+4), fill=color)
            draw.text(tuple(start + 6), VIEWS[index], fill=color)
    canvas.save(case / "camera_poses.png")
    return {"points": len(points), "poses": {key: {"center_world": pose[0].tolist(),
                                                   "forward_world": pose[1].tolist()} for key, pose in poses.items()}}


def errors(anchor, target, pairs):
    _, _, _, delta = registration_samples(anchor, target, pairs)
    return {"matches": len(pairs.first_xy), "reprojectable": len(delta),
            "p90_px": float(np.percentile(delta, 90)) if len(delta) else None}


def support_ok(report, minimum, p90):
    return report["reprojectable"] >= minimum and report["p90_px"] <= p90


def colored_pairs(images, source_roi, pairs, rois, center, dst, reference):
    anchor = VIEWS.index(reference)
    rows = []
    for i, view in enumerate(VIEWS):
        if i == anchor or view not in pairs:
            continue
        matches = roi_matches(pairs[view], source_roi, rois[i])
        order = np.argsort(np.linalg.norm(matches.first_xy - center, axis=1))[:18]
        left, right = (Image.fromarray(images[j]) for j in (anchor, i))
        base = Image.new("RGB", (left.width + right.width, max(left.height, right.height) + 32), "white")
        base.paste(left, (0, 32))
        base.paste(right, (left.width, 32))
        row = ImageDraw.Draw(base)
        row.text((12, 8), f"{reference} to {view} | MASt3R matches closest to canonical patch; count in ROI {len(matches.first_xy)}", fill="black")
        for k, j in enumerate(order):
            first = matches.first_xy[j] + [0, 32]
            second = matches.second_xy[j] + [left.width, 32]
            color = COLORS[k % len(COLORS)]
            row.line([tuple(first), tuple(second)], fill=color, width=2)
            for x, y in (first, second):
                row.ellipse((x-6, y-6, x+6, y+6), outline=color, width=3)
        base.thumbnail((1000, 510), Image.Resampling.LANCZOS)
        rows.append(base)
    if rows:
        sheet = Image.new("RGB", (max(im.width for im in rows), sum(im.height for im in rows)), "white")
        top = 0
        for image in rows:
            sheet.paste(image, (0, top))
            top += image.height
        sheet.save(dst, quality=94)


def anchor_patch(roi, center=None):
    distance = distance_transform_edt(roi)
    if center is None:
        y, x = np.unravel_index(distance.argmax(), roi.shape)
        center = np.array([x, y], dtype=float)
    if not within(roi, center[None])[0] or distance[round(center[1]), round(center[0])] < 14:
        raise ValueError("Canonical patch lacks enough clearance inside source ROI")
    curve = center + np.array([[-11, 3], [-6, 0], [0, -2], [5, -2], [11, 0]])
    mask = np.zeros(roi.shape, np.uint8)
    cv2.polylines(mask, [np.rint(curve).astype(np.int32)], False, 1, 5, cv2.LINE_8)
    return center, curve, mask.astype(bool)


def mark_points(image, xy, selected, color=(255, 55, 45)):
    overlayed = image.copy()
    valid = within(np.ones(image.shape[:2], bool), xy) & selected
    for x, y in np.rint(xy[valid]).astype(int):
        cv2.circle(overlayed, (x, y), 4, color, -1)
    return overlayed


def sample_curve(curve):
    return np.concatenate([np.linspace(a, b, 10, endpoint=False) for a, b in zip(curve[:-1], curve[1:], strict=True)]
                          + [curve[-1:]])


def closeup(image, center, size=128):
    if not within(np.ones(image.shape[:2], bool), center)[0]:
        return image
    x, y = np.rint(center[0]).astype(int)
    height, width = image.shape[:2]
    left, top = np.clip([x - size // 2, y - size // 2], [0, 0], [max(0, width - size), max(0, height - size)])
    return cv2.resize(image[top:top + size, left:left + size], (280, 280), interpolation=cv2.INTER_NEAREST)


def shallow_visibility_candidates(source, cameras, roi, primary, evidence, reference):
    """Probe center and off-center surface patches for 1- or 2-view coverage."""
    distances = distance_transform_edt(roi)
    y, x = np.nonzero(distances >= 15)
    if not len(x):
        return []
    points = np.c_[x, y]
    far = np.linalg.norm(points - primary, axis=1) >= 35
    points = points[far]
    probes = [primary]
    if len(points):
        for axis in np.array([[1, 0], [0, 1], [-1, 0], [0, -1]]):
            point = points[np.argmax((points - primary) @ axis)]
            if all(np.linalg.norm(point - old) >= 32 for old in probes):
                probes.append(point)
    cases = []
    for point in probes:
        if np.array_equal(point, primary):
            continue
        try:
            _, _, mask = anchor_patch(roi, point)
            surface = fit_surface(source, roi, point, 26)
        except ValueError as error:
            cases.append({"anchor_xy": point.tolist(), "reason": str(error)})
            continue
        y, x = np.nonzero(mask)
        per_view = {}
        for view in VIEWS:
            if view == reference:
                per_view[view] = {"state": str(ViewState.VISIBLE_REGISTERED)}
                continue
            _, _, _, visible, occluded, outside = forward_samples(source, cameras[view], surface, np.c_[x, y])
            state = ViewState.VISIBILITY_UNKNOWN
            if evidence[view]["registration_pass"]:
                if outside.all():
                    state = ViewState.OUT_OF_VIEW_VERIFIED
                elif (occluded | outside).all():
                    state = ViewState.OCCLUDED_VERIFIED
            if visible.any():
                state = ViewState.VISIBLE_REGISTRATION_FAILED
            per_view[view] = {"state": str(state), "depth_visible": int(visible.sum()),
                              "depth_occluded": int(occluded.sum()), "out_of_view": int(outside.sum())}
        apparent = 1 + sum(row.get("depth_visible", 0) > 0 for row in per_view.values())
        cases.append({"anchor_xy": point.tolist(), "surface": surface.kind, "views": per_view,
                      "apparent_visible_view_count": apparent,
                      "confirmed_absent_view_count": sum(row["state"] in ABSENT for row in per_view.values()),
                      "purpose": "Candidate screening. Visible targets still require local correspondence and a new P0–P5 audit."})
    return cases


def run_case(case, product, images, baseline, code, center_override=None, model_cache=None, calibration=None,
             reference=ANCHOR, mask_override=None):
    cameras, pairs, provenance = cache_for_case(model_cache or case, product, baseline, reference)
    report = {"source_id": product.source_id, "defect_code": code, "anchor_view": reference,
              "image_sha256": {c.view: file_sha(c.image) for c in product.captures},
              "model_provenance": provenance, "observed_mast3r_pairs": len(pairs),
              "generated_model_calls": 0, "new_generation_allowed": False,
              "status": "blocked", "coordinates": "Original image pixels. VGGT scale is relative.",
              "stages": {"P0": "pending", "P1": "pending", "P2": "pending",
                         "P3": "pending", "P4": "pending", "P5": "pending"}}
    if len(cameras) != 5:
        report["reason"] = "Five original-resolution cameras are pending"
        return report
    validate_cameras([cameras[v] for v in VIEWS], images)
    rois = [diagnostic_roi(im) for im in images]
    signed_roi = product.source_id == BASELINE_SOURCE and baseline is not None
    if signed_roi:
        rois = [read_mask(baseline / "endcap-restored" / v / "roi.png", im.shape[:2])
                for v, im in zip(VIEWS, images, strict=True)]
    report["roi_method"] = "historical reviewed ROI rasters" if signed_roi else "border foreground proposal, requires review"
    report["P0"] = p0(case, cameras, images, rois)
    report["stages"]["P0"] = "diagnostic_artifacts_written"
    ai = VIEWS.index(reference)
    try:
        anchor_center = center_override
        if anchor_center is None and signed_roi and reference == ANCHOR:
            anchor_center = np.array([813., 482.])
        radius = 26
        if mask_override is None:
            center, curve, mask = anchor_patch(rois[ai], anchor_center)
        else:
            if (mask_override.shape != rois[ai].shape or mask_override.dtype != bool or mask_override.sum() < 8
                    or (mask_override & ~rois[ai]).any()):
                raise ValueError("Transferred candidate must lie inside the original-grid surface ROI")
            if product.item == "eraser" and code == "HS" and calibration is not None:
                raise ValueError("E13 needs its own calibration-bound mask around the transferred center")
            mask = mask_override
            # Sample the long axis of the transferred shape for the line diagnostic.
            y, x = np.nonzero(mask)
            coords = np.c_[x, y].astype(float)
            center = coords.mean(axis=0)
            radius = max(radius, float(np.linalg.norm(coords - center, axis=1).max()))
            _, axes = np.linalg.eigh(np.cov(coords.T))
            along = coords @ axes[:, 1]
            curve = np.array([section.mean(axis=0)
                              for section in np.array_split(coords[np.argsort(along)], 7)])
        source = cameras[reference]
        if product.item == "eraser" and code == "HS" and calibration is not None:
            typical, cap = scratch_calibration(json.loads(calibration.read_text())["reference"])
            y, x = np.ogrid[:mask.shape[0], :mask.shape[1]]
            proposal = rois[ai] & ((x-center[0])**2 + (y-center[1])**2 <= 70**2)
            mask, guide = narrow_scratch_guide(images[ai], proposal, 42, typical)
            guide_path = case / "anchor-e13-guide.png"
            png(guide_path, guide)
            report["eraser_hs_policy"] = {"name": "adaptive", "seed": 42, "luminance_cap": cap,
                                         "guide_file": guide_path.name, "guide_sha256": file_sha(guide_path),
                                         "calibration_sha256": file_sha(calibration)}
            coords = np.column_stack(np.nonzero(np.max(np.abs(guide.astype(np.int16)-images[ai]), axis=-1) >= 6))[:, ::-1]
            _, axes = np.linalg.eigh(np.cov(coords.T))
            along = coords @ axes[:, 1]
            sections = np.array_split(coords[np.argsort(along)], 7)
            curve = np.array([section.mean(axis=0) for section in sections])
            radius = 70
        surface = fit_surface(source, rois[ai], center, radius)
        report["surface"] = {"kind": surface.kind, "center": surface.center.tolist(),
                             "normal": surface.normal.tolist(), "thickness_fraction": surface.thickness_fraction}
    except ValueError as error:
        report["reason"] = str(error)
        return report
    report["canonical_patch"] = {"center_xy": center.tolist(), "curve_xy": curve.tolist(), **defect_shape(mask)}
    png(case / "canonical-mask.png", mask.astype(np.uint8) * 255)
    point_cells, line_cells, mask_cells, visibility_cells, rows = [], [], [], [], []
    point_details, line_details, mask_details, visibility_details = [], [], [], []
    curve_samples = sample_curve(curve)
    anchor_features = surface_features(images[ai]) if pairs else None
    if pairs:
        colored_pairs(images, rois[ai], pairs, rois, center, case / "correspondence_pairs.jpg", reference)
        report["stages"]["P1"] = "diagnostic_artifacts_written"
    evaluated_cameras = dict(cameras)
    vectors = np.zeros((*mask.shape, len(VIEWS)), dtype=np.uint8)
    for index, (view, image, roi) in enumerate(zip(VIEWS, images, rois, strict=True)):
        target = cameras[view]
        yy, xx = np.indices(mask.shape)
        if index == ai:
            vectors[..., index][mask] = Visibility.VISIBLE
            mapping = np.full((*mask.shape, 2), -1, np.int32)
            mapping[mask] = np.c_[xx[mask], yy[mask]]
            row = {"state": str(ViewState.VISIBLE_REGISTERED), "area_ratio": 1., "roi_intrusion_px": 0,
                   "cycle_p90_px": 0., **defect_shape(mask)}
        else:
            pair = pairs.get(view, Correspondence(np.empty((0, 2)), np.empty((0, 2))))
            dense = roi_matches(pair, rois[ai], roi)
            independent = (roi_matches(unique_matches(anchor_features, surface_features(image)), rois[ai], roi)
                           if view in pairs else pair)
            near = np.linalg.norm(dense.first_xy - center, axis=1) <= 55
            local_dense = Correspondence(dense.first_xy[near], dense.second_xy[near])
            near_i = np.linalg.norm(independent.first_xy - center, axis=1) <= 55
            local_sparse = Correspondence(independent.first_xy[near_i], independent.second_xy[near_i])
            global_check = errors(source, target, independent)
            reverse_correspondence = Correspondence(independent.second_xy, independent.first_xy)
            reverse_check = errors(target, source, reverse_correspondence)
            raw_global, raw_reverse = global_check, reverse_check
            fit = {"accepted": False, "reason": "raw_pose_supported_or_pair_missing"}
            if view in pairs and not (support_ok(global_check, 16, 12.) and support_ok(reverse_check, 16, 12.)):
                training = Correspondence(dense.first_xy[~near], dense.second_xy[~near])
                updated, fit = refine_pose(source, target, training)
                if fit["accepted"]:
                    forward = errors(source, updated, independent)
                    backward = errors(updated, source, reverse_correspondence)
                    if support_ok(forward, 16, 12.) and support_ok(backward, 16, 12.):
                        target, global_check, reverse_check = updated, forward, backward
                        evaluated_cameras[view] = updated
                    else:
                        fit = {**fit, "accepted": False, "reason": "independent_reverse_or_forward_gate_failed"}
            dense_check, local_check = errors(source, target, local_dense), errors(source, target, local_sparse)
            registered = support_ok(global_check, 16, 12.) and support_ok(reverse_check, 16, 12.)
            local_ok = support_ok(dense_check, 12, 8.) and support_ok(local_check, 3, 6.)
            mapping, row = project_patch(source, target, surface, mask, roi,
                                         registered=registered, locally_matched=local_ok,
                                         canonical_visibility=vectors[..., index])
            row.update(independent_reprojection_p90_px=global_check["p90_px"],
                       independent_reprojection_matches=global_check["reprojectable"],
                       independent_reverse_p90_px=reverse_check["p90_px"],
                       local_independent_p90_px=local_check["p90_px"], local_mast3r_p90_px=dense_check["p90_px"],
                       local_independent_matches=local_check["reprojectable"],
                       registration_pass=registered, local_match_pass=local_ok,
                       raw_pose_forward_p90_px=raw_global["p90_px"], raw_pose_reverse_p90_px=raw_reverse["p90_px"],
                       pose_refinement_accepted=fit["accepted"], pose_refinement_reason=fit["reason"])
        eye, _ = camera_pose(target)
        facing = surface.normal @ (eye - surface.center) / np.linalg.norm(eye - surface.center)
        center_uv, center_z, _, center_visible, _, _ = forward_samples(source, target, surface, center[None])
        line_uv, line_z, _, line_visible, line_occluded, _ = forward_samples(source, target, surface, curve_samples)
        point_image = mark_points(image, center_uv, center_z > 0)
        line_image = mark_points(image, line_uv, line_z > 0)
        point_cells.append((f"{view} | 3D projected point", point_image))
        line_cells.append((f"{view} | 3D projected curve", line_image))
        if row["state"] == ViewState.VISIBLE_REGISTERED:
            visibility = mark_points(image, line_uv, line_visible, (20, 250, 90))
            visibility = mark_points(visibility, line_uv, ~line_visible, (255, 190, 30))
        elif row["state"] == ViewState.OCCLUDED_VERIFIED:
            visibility = mark_points(image, line_uv, line_occluded, (250, 45, 55))
        else:
            visibility = mark_points(image, line_uv, np.ones(len(line_uv), dtype=bool), (255, 190, 30))
        visibility_cells.append((f"{view} | {row['state']}", visibility))
        target_mask = mapping[..., 0] >= 0
        yy, xx = np.nonzero(mask)
        mask_uv, mask_z, _, _, _, _ = forward_samples(source, target, surface, np.c_[xx, yy])
        valid = (mask_z > 0) & within(np.ones(roi.shape, bool), mask_uv)
        candidate = np.zeros_like(roi, dtype=np.uint8)
        u, v = np.rint(mask_uv[valid]).astype(int).T
        candidate[v, u] = 1
        if target_mask.any():
            diagnostic = overlay(image, target_mask, np.zeros_like(roi))
        else:
            diagnostic = image.copy()
            diagnostic[candidate > 0] = (255, 177, 58)
        mask_cells.append((f"{view} | {row['state']}", diagnostic))
        for details, raster in ((point_details, point_image), (line_details, line_image),
                                (mask_details, diagnostic), (visibility_details, visibility)):
            details.append((f"{view} | projected region close-up", closeup(raster, center_uv)))
        row.update(view=view, viewing_angle_deg=float(np.degrees(np.arccos(np.clip(facing, -1, 1)))),
                   projected_center_xy=center_uv[0].tolist() if np.isfinite(center_uv[0]).all() else None,
                   projected_center_depth_supported=bool(center_visible[0]), final_mask_px=int(target_mask.sum()))
        if row.get("pose_refinement_accepted"):
            row["evaluated_extrinsic"] = target.extrinsic.tolist()
        png(case / view / "projected-mask.png", target_mask.astype(np.uint8) * 255)
        if center_override is not None or mask_override is not None:
            png(case / view / "diagnostic-forward-mask.png", candidate * 255)
        png(case / view / "roi.png", roi.astype(np.uint8) * 255)
        np.savez_compressed(case / view / "canonical-map.npz", anchor_xy=mapping)
        row["mapping_sha256"] = file_sha(case / view / "canonical-map.npz")
        row["roi_sha256"] = file_sha(case / view / "roi.png")
        row["mask_sha256"] = file_sha(case / view / "projected-mask.png")
        rows.append(row)
    for filename, cells, details in (
        ("point_projection.jpg", point_cells, point_details), ("line_projection.jpg", line_cells, line_details),
        ("mask_projection.jpg", mask_cells, mask_details), ("visibility_review.jpg", visibility_cells, visibility_details),
    ):
        board([cells, details], case / filename)
    statuses = {row["state"] for row in rows}
    visible_count = sum(row["state"] == ViewState.VISIBLE_REGISTERED for row in rows)
    unresolved = int((vectors[mask] == Visibility.UNKNOWN).any(axis=-1).sum())
    vector_path = case / "canonical-visibility.npz"
    np.savez_compressed(vector_path, visibility=vectors)
    p5_pass = unresolved == 0 and statuses <= ({ViewState.VISIBLE_REGISTERED} | ABSENT) and all(
        row["viewing_angle_deg"] < 90 for row in rows if row["state"] == ViewState.VISIBLE_REGISTERED)
    report.update(views=rows, registered_visible_views=visible_count,
                  canonical_visibility_sha256=file_sha(vector_path), unresolved_canonical_pixels=unresolved,
                  verified_invisible_views=sum(row["state"] in ABSENT for row in rows),
                  validated_one_or_two_views=p5_pass and visible_count in (1, 2))
    report["off_center_visibility_screen"] = shallow_visibility_candidates(
        source, evaluated_cameras, rois[ai], center, {row["view"]: row for row in rows}, reference)
    report["stages"].update(P2="diagnostic_artifacts_written", P3="diagnostic_artifacts_written",
                            P4="projected_candidate", P5="numerical_candidate" if p5_pass else "failed")
    report["status"] = "review_required" if p5_pass else "blocked"
    report["reason"] = ("Independent review of each view, physical surface and ROI required"
                        if p5_pass else "Registration, visibility or view direction not established in all views")
    report["new_generation_allowed"] = False
    return report


def save_metrics(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def publish_report(output, catalog_size, reports, baseline):
    geometry_count = sum(r["p0_available"] for r in reports.values())
    match_count = sum(r["complete_ma_matches"] for r in reports.values())
    candidate_count = sum(r["status"] == "review_required" for r in reports.values())
    rare_count = sum(r["validated_limited_view_candidate"] for r in reports.values())
    pair_path = output / "pair-transfer-manifest.json"
    pair_summary = json.loads(pair_path.read_text()) if pair_path.is_file() else None
    write_json(output / "manifest.json", {
        "dataset_classes": catalog_size, "audited_classes": len(reports),
        "classes_with_five_view_vggt": geometry_count, "classes_with_four_mast3r_pairs": match_count,
        "classes_requiring_physical_review": candidate_count, "limited_view_numerical_candidates": rare_count,
        "new_anomalyany_calls": 0, "baseline": baseline, "historical_pair_transfer": pair_summary, "classes": reports,
    })
    lines = [
        "# 시점 반영 검증", "",
        f"정상 제품 전체 카탈로그 {catalog_size}개 클래스 중 {len(reports)}개를 감사했다.",
        f"VGGT 5시점 {geometry_count}개 클래스, MASt3R 기준–대상 4쌍 {match_count}개 클래스.",
        f"수치 게이트 통과 후 물리 검수 대기 {candidate_count}개, 1–2시점 수치 후보 {rare_count}개.",
        "이 실행에서 AnomalyAny를 호출한 횟수는 0회다. 수치 후보와 모델 생성 승인을 구분한다.", "",
        "| 클래스 | VGGT P0 | MASt3R 4쌍 | 정합된 가시 뷰 | 확인된 비가시 뷰 | 보류 이유 |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for item, record in reports.items():
        visible, invisible = record["visible"], record["invisible"]
        lines.append(f"| [{item}]({item}/manifest.json) | {record['p0_available']} | {record['complete_ma_matches']} | "
                     f"{visible if visible is not None else '-'} | {invisible if invisible is not None else '-'} | "
                     f"{record['reason']} |")
    lines.extend(("", "가려짐에는 정합을 통과한 카메라의 양의 깊이와 전방 가림 증거가 필요하다.",
                  "정합 실패, 불명확한 깊이, ROI 검수 미완료는 별도로 기록했다.",
                  "마스크 그림의 초록색은 투영 검사 통과 영역이고 주황색은 기각된 전방 투영 후보를 표시한다.",
                  "카메라와 표면의 길이는 모델 상대 단위다. 모든 영상 오차는 원본 픽셀 단위다.",
                  ""))
    (output / "validation-report.md").write_text("\n".join(lines), encoding="utf-8")


def run(args):
    if args.data.resolve() in (args.output.resolve(), *args.output.resolve().parents):
        raise ValueError("Output must be outside source data")
    cv2.setNumThreads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = check_baseline(args.baseline, args.output) if args.baseline else None
    cases, observed = case_manifest(args.data)
    selected = set(args.items or cases)
    if selected - cases.keys():
        raise ValueError("Requested class lacks a complete normal product")
    rows, reports = [], {}
    for item, product in cases.items():
        if item not in selected:
            continue
        case = args.output / item
        case.mkdir(exist_ok=True)
        case_code = args.defect_code or next((code for code in ("HS", "PS", "CH", "YW", "ZW", "AK", "BX", "QS")
                                              if code in observed[item]), None)
        if args.defect_code and args.defect_code not in observed[item]:
            raise ValueError(f"{item}: requested defect code not found among observed NG labels")
        try:
            center = np.asarray(args.center) if args.center is not None else None
            cache = args.model_cache / item if args.model_cache else None
            record = run_case(case, product, load_product(product, {})[0], args.baseline, case_code, center,
                              model_cache=cache, calibration=args.eraser_hs_calibration, reference=args.anchor)
        except ValueError as error:
            record = {"source_id": product.source_id, "status": "blocked", "reason": str(error),
                      "generated_model_calls": 0, "new_generation_allowed": False}
        record["observed_ng_codes"] = sorted(observed[item])
        write_json(case / "manifest.json", record)
        save_metrics(case / "geometry_metrics.csv", record.get("views", []))
        rows.extend({"item": item, **row} for row in record.get("views", []))
        reports[item] = {"status": record["status"], "reason": record["reason"],
                         "visible": record.get("registered_visible_views"),
                         "invisible": record.get("verified_invisible_views"),
                         "p0_available": "P0" in record,
                         "complete_ma_matches": record.get("observed_mast3r_pairs") == 4,
                         "validated_limited_view_candidate": record.get("validated_one_or_two_views", False)}
        print(item, reports[item], flush=True)
    save_metrics(args.output / "geometry_metrics.csv", rows)
    publish_report(args.output, len(cases), reports, baseline)
    representative = args.output / "end_cap"
    for name in ("camera_poses.png", "surface_pointcloud.ply", "correspondence_pairs.jpg",
                 "point_projection.jpg", "line_projection.jpg", "mask_projection.jpg", "visibility_review.jpg"):
        if (representative / name).is_file():
            shutil.copyfile(representative / name, args.output / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--items", nargs="+")
    parser.add_argument("--center", type=float, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--anchor", choices=VIEWS, default=ANCHOR)
    parser.add_argument("--model-cache", type=Path)
    parser.add_argument("--eraser-hs-calibration", type=Path)
    parser.add_argument("--defect-code", choices=("AK", "BX", "CH", "HS", "PS", "QS", "YW", "ZW"))
    args = parser.parse_args()
    if args.center is not None and (not args.items or len(args.items) != 1):
        parser.error("--center requires exactly one --items class")
    if args.defect_code and (not args.items or len(args.items) != 1):
        parser.error("--defect-code requires exactly one --items class")
    run(args)
