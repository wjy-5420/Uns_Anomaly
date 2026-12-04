"""Reaggregate measured Real-IAD annotations after checking the current mirror paths."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import median

from fiveview.output import write_json
from fiveview.roi import file_sha
from fiveview.types import VIEWS
from scripts.realiad_visibility_audit import PATTERNS, STATUS, chart, classify_identity, scan, write_csv


def recheck(data, manifest, output):
    files, counts = scan(data)
    images, masks = set(), set()
    groups = defaultdict(dict)
    source_status = {}
    per_view, annotations, sizes = Counter(), Counter(), defaultdict(list)
    positions = []
    with manifest.open(newline="") as stream:
        for row in csv.DictReader(stream):
            path, mask = row["image_path"], row["mask_path"]
            view = row["view_id"]
            state = row["annotation_status"]
            capture = row["capture_id"]
            if state not in {*STATUS, "UNKNOWN_ANNOTATION", "MISSING_VIEW", "INVALID_SAMPLE"}:
                raise ValueError(f"Unexpected annotation state: {state}")
            if view not in VIEWS or view in groups[capture]:
                raise ValueError(f"Duplicate or invalid capture view: {capture}/{view}")
            if path:
                if state == "MISSING_VIEW":
                    raise ValueError(f"Existing source marked missing: {path}")
                identity = classify_identity(path, None)
                if path not in files[".jpg"] or path in images or not identity:
                    raise ValueError(f"Missing, repeated, or invalid cached source: {path}")
                item, serial, status, code, stamp, actual_view = identity
                expected = f"{item}/{status}/{code}/{serial}/{stamp}"
                if (capture != expected or view != actual_view or row["product_id"] != f"{item}/{serial}"
                        or row["category"] != item or row["defect_type"] != code or row["timestamp"] != stamp):
                    raise ValueError(f"Cached capture identity disagrees with file: {path}")
                source_status[capture] = (item, status, code)
                images.add(path)
            elif state != "MISSING_VIEW":
                raise ValueError(f"Image slot without a verified missing-view state: {capture}/{view}")
            if mask:
                if mask not in files[".png"] or mask in masks or Path(path).with_suffix(".png").as_posix() != mask:
                    raise ValueError(f"Mask no longer matches its cached image: {mask}")
                masks.add(mask)
            if state == "OK_VERIFIED" and (not path or status != "OK"):
                raise ValueError(f"Normality requires independent normal-source evidence: {capture}/{view}")
            if state == "NG_ANNOTATED":
                if not path or status != "NG" or not mask or int(row["mask_pixels"]) <= 0:
                    raise ValueError(f"Invalid positive observation: {capture}/{view}")
                sizes[item, code, view].append(int(row["mask_pixels"]))
                positions.append({k: row[k] for k in ("category", "defect_type", "view_id", "capture_id",
                                                       "mask_pixels", "center_x", "center_y")})
            annotations[state] += 1
            groups[capture][view] = STATUS.get(state, "?")
    if images != files[".jpg"].keys() or masks != files[".png"].keys():
        raise ValueError("Mirror paths changed; refresh the full mask audit before aggregating")
    product_counts, pattern_counts, cooccurrence = Counter(), Counter(), Counter()
    group_patterns = {}
    for capture, ordered in groups.items():
        if set(ordered) != set(VIEWS):
            raise ValueError(f"Incomplete capture-state record: {capture}")
        if capture not in source_status:
            raise ValueError(f"Capture has no original source for its state records: {capture}")
        item, status, code = source_status[capture]
        product_counts[item, status, code] += 1
        if status != "NG":
            continue
        pattern = "".join(ordered[v] for v in VIEWS)
        group_patterns[capture] = pattern
        pattern_counts[item, code, pattern] += 1
        for a in VIEWS:
            per_view[item, code, a, ordered[a]] += 1
            for b in VIEWS:
                cooccurrence[item, code, a, b] += ordered[a] == ordered[b] == "1"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "product_counts.csv", [
        dict(category=a, source_status=b, defect_type=c, captures=n) for (a,b,c), n in sorted(product_counts.items())])
    write_csv(output / "category_defect_view_patterns.csv", [
        dict(category=a, defect_type=b, pattern=c, captures=n, complete="?" not in c)
        for (a,b,c), n in sorted(pattern_counts.items())])
    exact = {p: sum(n for (_,_,k), n in pattern_counts.items() if p == k) for p in PATTERNS}
    write_csv(output / "complete_view_patterns.csv", [dict(pattern=p,captures=n) for p,n in exact.items()])
    write_csv(output / "view_frequency.csv", [
        dict(category=a, defect_type=b, view=c, observation=d, captures=n)
        for (a,b,c,d),n in sorted(per_view.items())])
    write_csv(output / "view_cooccurrence.csv", [
        dict(category=a, defect_type=b, view_a=c, view_b=d, captures=n)
        for (a,b,c,d),n in sorted(cooccurrence.items())])
    write_csv(output / "positive_mask_area.csv", [
        dict(category=a, defect_type=b, view=c, masks=len(values), median_px=median(values))
        for (a,b,c),values in sorted(sizes.items())])
    for row in positions:
        row["pattern"] = group_patterns[row["capture_id"]]
    write_csv(output / "positive_centers.csv", positions)
    lower = Counter()
    charts = output / "category_distribution_charts"
    charts.mkdir(exist_ok=True)
    for item in sorted({key[0] for key in product_counts}):
        by_count = Counter()
        for (category, _, pattern), number in pattern_counts.items():
            if item == category:
                by_count[pattern.count("1")] += number
                lower[pattern.count("1"), "?" in pattern] += number
        chart({f"{n} positive": by_count[n] for n in range(6)}, charts / f"{item}.png")
    write_json(output / "recheck.json", {
        "files": dict(counts), "capture_groups": len(groups), "categories": len({key[0] for key in product_counts}),
        "states": dict(annotations), "complete_patterns": exact,
        "positive_counts": [{"known_positive_views": n, "has_unknown": unknown, "captures": total}
                            for (n,unknown),total in sorted(lower.items())],
        "input_manifest_sha256": file_sha(manifest), "revalidated": "live path inventory and capture identities",
        "mask_pixel_measurements": "reused prior full scan; bytes were not redecoded",
        "generation_priors_approved": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.data.resolve() in (args.output.resolve(), *args.output.resolve().parents):
        parser.error("Output must be outside source data")
    recheck(args.data.resolve(), args.manifest, args.output)
