"""Audit the current Real-IAD mirror and its annotation contract in source coordinates."""
import argparse
from collections import Counter, defaultdict
import csv
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from fiveview.data import FILENAME, RESOLVED_CODES
from fiveview.output import write_json
from fiveview.roi import file_sha
from fiveview.types import VIEWS

SIZE = 48
PATTERNS = [format(n, "05b") for n in range(1, 32)]
STATUS = {"NG_ANNOTATED": "1", "OK_VERIFIED": "0"}
NORMAL_SPLITS = {"train", "validation", "test"}


def read_index(path):
    with path.open(newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            if row["image_path"] in rows:
                raise ValueError("Duplicate image path in canonical source manifest")
            rows[row["image_path"]] = row
    return rows


def scan(root):
    files = defaultdict(dict)
    counts = Counter()
    for directory, _, names in os.walk(root):
        for name in names:
            suffix = Path(name).suffix.lower()
            if suffix in (".jpg", ".png"):
                path = Path(directory) / name
                rel = path.relative_to(root).as_posix()
                files[suffix][rel] = path
                counts[suffix] += 1
    return files, counts


def classify_identity(rel, metadata):
    match = FILENAME.fullmatch(Path(rel).name)
    if match is None:
        return None
    item, serial, status, code, view, stamp = match.groups()
    code = code or "OK"
    parts = Path(rel).parts[:-1]
    if parts[:2] == (item, item):
        parts = parts[1:]
    serial_id = parts[-1] if parts else ""
    tree = parts[:-1]
    resolved = (len(tree) == 3 and (item, serial, stamp, tree[-1], code) in RESOLVED_CODES)
    if (not serial_id.startswith("S") or not serial_id[1:].isdigit() or int(serial_id[1:]) != int(serial)
            or tree != ((item, status) if status == "OK" else (item, status, code)) and not resolved):
        return None
    if metadata and any(metadata[key] != expected for key, expected in
                        (("category", item), ("status", status), ("view", view), ("defect_type", code))):
        return None
    return item, f"S{int(serial):04d}", status, code, stamp, view


def measure(mask):
    y, x = np.nonzero(mask)
    xy = np.stack((x, y), axis=1).astype(float)
    center = xy.mean(axis=0)
    if len(xy) > 1:
        _, axes = np.linalg.eigh(np.cov(xy.T))
        diameter = np.ptp((xy - center) @ axes, axis=0) + 1
        angle = float(np.degrees(np.arctan2(axes[1, 1], axes[0, 1])) % 180)
    else:
        diameter, angle = (1., 1.), None
    h, w = mask.shape
    return {"mask_pixels": len(x), "center_x": float(center[0]), "center_y": float(center[1]),
            "major_length_px": float(diameter[1]), "minor_width_px": float(diameter[0]), "angle_deg": angle,
            "image_edge_distance_px": int(min(x.min(), y.min(), w-1-x.max(), h-1-y.max()))}


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def chart(counts, path):
    image = Image.new("RGB", (590, 178), "white")
    draw = ImageDraw.Draw(image)
    peak = max(counts.values(), default=1)
    for i, (label, value) in enumerate(counts.items()):
        y = 7 + i * 28
        draw.text((8, y), str(label), fill="black")
        draw.rectangle((96, y, 96 + 405 * value / max(peak, 1), y + 15), fill=(32, 103, 181))
        draw.text((510, y), str(value), fill="black")
    image.save(path)


def draw_grid(data, path, kinds=("center", "occupancy")):
    panel = 144
    image = Image.new("RGB", (5 * panel, len(kinds) * (panel + 21)), "white")
    draw = ImageDraw.Draw(image)
    for i, view in enumerate(VIEWS):
        for j, key in enumerate(kinds):
            target = data.get((view, key))
            top = j * (panel + 21)
            draw.text((i * panel + 5, top + 4), f"{view} {key}", fill="black")
            if target is None:
                continue
            scaled = np.log1p(target)
            palette = cv2.applyColorMap((scaled * 255 / max(float(scaled.max()), 1e-9)).astype(np.uint8),
                                        cv2.COLORMAP_INFERNO)
            tile = Image.fromarray(cv2.cvtColor(palette, cv2.COLOR_BGR2RGB)).resize((panel, panel))
            image.paste(tile, (i * panel, top + 21))
    image.save(path)


def run(args):
    root, out = args.data.resolve(), args.output.resolve()
    if root in (out, *out.parents):
        raise ValueError("Output must be outside Real-IAD")
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    index = read_index(args.metadata)
    contract = read_index(args.contract)
    files, counts = scan(root)
    print(f"current mirror file counts {dict(counts)}, canonical rows {len(index)}", flush=True)
    current = set(files[".jpg"])
    groups = defaultdict(lambda: defaultdict(list))
    reasons = Counter()
    masks_used = set()
    grayscale_values = set()
    split_groups = defaultdict(set)
    for rel, path in files[".jpg"].items():
        meta = index.get(rel)
        identity = classify_identity(rel, meta)
        if identity is None:
            reasons["invalid_image_identity"] += 1
            continue
        item, serial, status, code, stamp, view = identity
        split = (meta or {}).get("split")
        if split in NORMAL_SPLITS:
            split_groups[item, serial].add(split)
        groups[item, serial, status, code, stamp][view].append((rel, path))
    leaks = {key for key, splits in split_groups.items() if len(splits) > 1}
    results, unknown, products = [], [], []
    all_patterns, pairs, per_view = Counter(), Counter(), Counter()
    sparse_positive_counts, product_label_counts = Counter(), Counter()
    heat = defaultdict(dict)
    for pos, ((item, serial, status, code, stamp), observations) in enumerate(sorted(groups.items())):
        pattern = []
        product_id = f"{item}/{serial}"
        capture_id = f"{item}/{status}/{code}/{serial}/{stamp}"
        for view in VIEWS:
            row = {"category": item, "product_id": product_id, "sample_id": serial,
                   "capture_id": capture_id, "timestamp": stamp, "defect_type": code, "view_id": view}
            found = observations.get(view, [])
            state, reason = "MISSING_VIEW", "capture_image_missing"
            if len(found) > 1:
                state, reason = "INVALID_SAMPLE", "duplicate_capture_view"
                row["image_path"] = ";".join(p[0] for p in found)
            elif found:
                rel, image_path = found[0]
                meta = index.get(rel, {})
                label = contract.get(rel, {})
                paired = str(Path(rel).with_suffix(".png"))
                mask_path = files[".png"].get(paired)
                if mask_path:
                    masks_used.add(paired)
                split = meta.get("split", "")
                row.update(image_path=rel, mask_path=paired if mask_path else "", dataset_split=split,
                           split_origin=meta.get("split_origin", ""), contract_mask_status=label.get("mask_status", ""),
                           calibration_allowed=(item, serial) not in leaks and split == "train")
                if meta.get("mask_path") and meta["mask_path"] != paired:
                    state, reason = "INVALID_SAMPLE", "manifest_mask_path_mismatch"
                elif meta.get("mask_path") and not mask_path:
                    state, reason = "UNKNOWN_ANNOTATION", "manifest_mask_missing_from_mirror"
                elif meta.get("readable") == "False":
                    state, reason = "INVALID_SAMPLE", "canonical_image_unreadable"
                else:
                    try:
                        with Image.open(image_path) as image:
                            w, h = image.size
                            image.verify()
                        if meta.get("width") and (int(float(meta["width"])), int(float(meta["height"]))) != (w, h):
                            raise ValueError("image_extent_differs_from_manifest")
                        row.update(width=w, height=h)
                        if status == "OK" and not mask_path and meta.get("status") == "OK":
                            state, reason = "OK_VERIFIED", "canonical_normal_label"
                        elif not mask_path:
                            state, reason = "UNKNOWN_ANNOTATION", "missing_view_annotation"
                        else:
                            raster = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
                            if raster is None or raster.ndim != 2 or raster.dtype != np.uint8 or raster.shape != (h, w):
                                raise ValueError("invalid_annotation_raster")
                            histogram = cv2.calcHist([raster], [0], None, [256], [0, 256]).ravel()
                            levels = np.flatnonzero(histogram)
                            grayscale_values.update(map(int, levels))
                            mask = raster > 0
                            if status == "OK" and mask.any():
                                raise ValueError("positive_mask_on_normal_original")
                            if mask.any():
                                state, reason = "NG_ANNOTATED", "valid_positive_mask"
                                row.update(measure(mask))
                                recorded_area = label.get("original_positive_pixels")
                                if recorded_area and row["mask_pixels"] != int(float(recorded_area)):
                                    reasons["canonical_mask_area_differs"] += 1
                                row["opaque_ge128_pixels"] = int((raster >= 128).sum())
                                # Team-release semantics use grayscale > 0; retain an alternate count.
                                row["nonbinary_mask"] = bool(not set(levels).issubset({0, 1})
                                                             and not set(levels).issubset({0, 255}))
                                scopes = ("descriptive_all", "development_train") if row["calibration_allowed"] else ("descriptive_all",)
                                for scope in scopes:
                                    grid = heat[scope, item, code]
                                    central = grid.setdefault((view, "center"), np.zeros((SIZE, SIZE), np.float32))
                                    occupied = grid.setdefault((view, "occupancy"), np.zeros_like(central))
                                    central[int(row["center_y"] * SIZE / h), int(row["center_x"] * SIZE / w)] += 1
                                    occupied += cv2.resize(mask.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                            else:
                                state, reason = "UNKNOWN_ANNOTATION", "empty_mask_does_not_verify_normality"
                    except (OSError, ValueError) as error:
                        state, reason = "INVALID_SAMPLE", str(error)
            row.update(annotation_status=state, reason=reason)
            symbol = STATUS.get(state, "?")
            pattern.append(symbol)
            results.append(row)
            per_view[item, code, view, state] += 1
            if state not in STATUS:
                unknown.append({"capture_id": capture_id, "view_id": view, "status": state, "reason": reason,
                                "image_path": row.get("image_path", "")})
        sequence = "".join(pattern)
        product_label_counts[status] += 1
        products.append({"category": item, "defect_type": code, "capture_id": capture_id,
                         "product_status": status, "annotation_pattern": sequence})
        if status == "NG":
            all_patterns[item, code, sequence] += 1
            sparse_positive_counts[sequence.count("1"), "?" in sequence] += 1
            for i, first in enumerate(VIEWS):
                for j, second in enumerate(VIEWS):
                    if pattern[i] == pattern[j] == "1":
                        pairs[item, code, first, second] += 1
        if (pos + 1) % 2500 == 0:
            print(f"audited {pos + 1}/{len(groups)} capture groups", flush=True)
    write_csv(out / "product_view_manifest.csv", results)
    write_csv(out / "product_capture_patterns.csv", products)
    write_csv(out / "annotation_unknown_report.csv", unknown)
    write_csv(out / "category_defect_view_patterns.csv", [
        dict(category=a, defect_type=b, pattern=c, cases=n, complete="?" not in c)
        for (a, b, c), n in sorted(all_patterns.items())])
    by_category, by_defect, total = Counter(), Counter(), Counter()
    for (item, code, pattern), n in all_patterns.items():
        by_category[item, pattern] += n
        by_defect[code, pattern] += n
        total[pattern] += n
    for name, dimension, counter in (("category_view_distribution.csv", "category", by_category),
                                     ("defect_type_view_distribution.csv", "defect_type", by_defect)):
        write_csv(out / name, [{dimension: key, "pattern": p, "cases": n, "complete": "?" not in p}
                               for (key, p), n in sorted(counter.items())])
    write_csv(out / "category_defect_view_status.csv", [
        dict(category=a, defect_type=b, view=c, status=d, cases=n)
        for (a, b, c, d), n in sorted(per_view.items())])
    write_csv(out / "view_cooccurrence.csv", [dict(category=a, defect_type=b, view_a=c, view_b=d, cases=n)
                                              for (a, b, c, d), n in sorted(pairs.items())])
    charts = out / "category_distribution_charts"
    charts.mkdir(exist_ok=True)
    for item in sorted({a for a, _ in by_category}):
        chart({str(n): sum(v for (a, p), v in by_category.items() if a == item and p.count("1") == n)
               for n in range(6)}, charts / f"{item}.png")
    heatdir = out / "defect_location_heatmaps"
    for (scope, item, code), raster in heat.items():
        folder = heatdir / scope / item
        folder.mkdir(parents=True, exist_ok=True)
        draw_grid(raster, folder / f"{code}.png")
        np.savez_compressed(folder / f"{code}.npz", **{f"{v}_{k}": a for (v, k), a in raster.items()})
    annotated = Counter(r["annotation_status"] for r in results)
    exact = {p: total[p] for p in PATTERNS}
    audit = {"files": dict(counts), "manifest_rows": len(index), "manifest_absent_images": len(index.keys()-current),
             "mirror_images_without_manifest": len(current-index.keys()), "matched_png_paths": len(masks_used),
             "orphan_png_paths": len(files[".png"].keys()-masks_used), "capture_groups": dict(product_label_counts),
             "annotation_states": dict(annotated), "source_identity_failures": dict(reasons),
             "exact_ng_patterns": exact, "partial_patterns": {p:n for p,n in sorted(total.items()) if "?" in p},
             "annotated_view_count": [{"n": n, "unknown_present": u, "products": v}
                                      for (n,u),v in sorted(sparse_positive_counts.items())],
             "grayscale_levels": sorted(grayscale_values), "nonbinary_positive_masks": sum(r.get("nonbinary_mask", False) for r in results),
             "conservative_serial_split_conflicts": len(leaks), "split_provenance": "existing team Windows notebook split; official split unverified",
             "official_split_verified": False, "metadata_sha256": file_sha(args.metadata), "contract_sha256": file_sha(args.contract),
             "heatmap_coordinate_system": "original raster normalized; no geometric alignment",
             "roi_normalized_metrics": "unavailable without verified NG instance ROI",
             "mask_rule": "Team release grayscale > 0; alternate >=128 count is diagnostic"}
    write_json(out / "dataset_audit.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "metadata", "contract", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
