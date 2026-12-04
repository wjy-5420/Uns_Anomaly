"""Find actual Real-IAD annotation examples with one or two marked cameras."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from fiveview.data import inventory, load_product
from fiveview.output import write_json
from fiveview.roi import file_sha, overlay
from scripts.viewpoint_validation import board


def positives(product):
    counts = []
    for capture in product.captures:
        if capture.gt is None:
            return None
        with Image.open(capture.gt) as mask:
            luminance = mask.convert("L")
            if luminance.getextrema()[1] == 0:
                counts.append(0)
            else:
                counts.append(int(np.count_nonzero(np.asarray(luminance))))
    return counts


def run(data, output):
    if data.resolve() in (output.resolve(), *output.resolve().parents):
        raise ValueError("Output must be outside source data")
    products, _, _ = inventory(data)
    output.mkdir(parents=True, exist_ok=True)
    cases, coverage = {}, {}
    for product in products:
        if product.code == "OK":
            continue
        rows = coverage.setdefault(product.item, {"complete_mask_sets_checked": 0, "unknown_mask_sets": 0})
        if (product.item, 1) in cases and (product.item, 2) in cases:
            continue
        amounts = positives(product)
        if amounts is None:
            rows["unknown_mask_sets"] += 1
            continue
        rows["complete_mask_sets_checked"] += 1
        count = sum(amount > 0 for amount in amounts)
        if count not in (1, 2) or (product.item, count) in cases:
            continue
        images, masks, _ = load_product(product, {}, allow_ng=True)
        actual = [int(mask.sum()) for mask in masks]
        if actual != amounts:
            raise ValueError("Annotation counts changed during review")
        rows["found_" + str(count)] = product.source_id
        entries = [{"view": c.view, "marked_pixels": n, "image_sha256": file_sha(c.image),
                    "mask_sha256": file_sha(c.gt)} for c, n in zip(product.captures, amounts, strict=True)]
        path = output / f"{product.item}-{count}-annotated-views.jpg"
        board([[(f"{c.view} | {n} annotated pixels", overlay(im, mask, np.zeros_like(mask)))
                for c, n, im, mask in zip(product.captures, amounts, images, masks, strict=True)]], path)
        cases[product.item, count] = {"item": product.item, "source_id": product.source_id,
                                      "annotated_views": count, "views": entries, "evidence": path.name}
        print(product.source_id, count, flush=True)
    write_json(output / "manifest.json", {"meaning": "Nonempty annotation count. Empty labels alone do not verify physical occlusion.",
               "reference_products": list(cases.values()), "case_selection": "first complete annotated normal-layout NG set per class and count",
               "coverage": coverage, "generated_results": 0})
    with (output / "visibility_references.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["item", "source_id", "annotated_views", "C1_px", "C2_px", "C3_px", "C4_px", "C5_px"])
        for row in cases.values():
            writer.writerow([row["item"], row["source_id"], row["annotated_views"],
                             *(view["marked_pixels"] for view in row["views"])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
