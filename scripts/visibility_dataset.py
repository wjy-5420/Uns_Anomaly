"""Audit five-view generated packages before inclusion in a dataset."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from fiveview.output import write_json
from fiveview.roi import file_sha, read_mask
from fiveview.types import VIEWS
from fiveview.visibility import dataset_eligible, product_label, raster_label, verify_split
from scripts.viewpoint_transfer import verified_inputs


def contained(root, relative):
    path = (root / relative).resolve()
    if root.resolve() not in path.parents:
        raise ValueError("Generation artifact escapes package directory")
    return path


def verify_package(root, data, splits, evidence):
    spec = json.loads((root / "manifest.json").read_text())
    identity = spec["identity"]
    record = evidence.get(identity["geometry_sha256"])
    if not record:
        raise ValueError("A separately supplied geometry and physical review are required")
    geometry, review = record
    if (file_sha(review) != identity.get("physical_review_sha256")
            or file_sha(geometry / "manifest.json") != identity["geometry_sha256"]):
        raise ValueError("Package and reviewed geometry provenance differ")
    geometry_report, product, originals, _, mappings = verified_inputs(
        SimpleNamespace(data=data, geometry=geometry, review=review))
    if (spec["source_id"] != product.source_id or spec["defect_id"] != identity["geometry_sha256"]
            or spec["defect_type"] != geometry_report["defect_code"]
            or spec["reference_view"] != geometry_report["anchor_view"]):
        raise ValueError("Package and review describe different defects or sources")
    if product.split_key != spec["product_id"] or [r["view"] for r in spec["views"]] != list(VIEWS):
        raise ValueError("Physical product or ordered C1–C5 state differs")
    labels = {}
    if spec.get("visibility_vector") != [row["visibility"] for row in spec["views"]]:
        raise ValueError("View visibility vector differs from per-view records")
    for source, row, expected, mapping in zip(originals, spec["views"], geometry_report["views"],
                                              mappings, strict=True):
        image_path, mask_path = (contained(root, row[key]) for key in ("image_path", "mask_path"))
        if file_sha(image_path) != row["image_sha256"] or file_sha(mask_path) != row["mask_sha256"]:
            raise ValueError("Package image or mask changed")
        with Image.open(image_path) as saved:
            result = np.asarray(saved.convert("RGB"))
        mask = read_mask(mask_path, source.shape[:2])
        if row["visibility"] != expected["state"] or not np.array_equal(mask, mapping[..., 0] >= 0):
            raise ValueError("Package replaced or omitted reviewed visible support")
        label = raster_label(source, result, mask, row["visibility"], verified=True)
        if label != row["label"]:
            raise ValueError("Physical view label disagrees with pixels")
        labels[row["view"]] = label
    if product_label(labels) != spec["product_label"] or labels != spec["per_view_label"]:
        raise ValueError("Product OR label differs from per-view labels")
    certified = spec["validation_status"] == "validated_images_pending_dataset_split"
    eligible = dataset_eligible(labels, certified, product.split_key in splits)
    return {"product_id": product.split_key, "views": labels, "product_label": product_label(labels),
            "split": splits.get(product.split_key), "eligible_for_training": eligible and splits[product.split_key] == "train",
            "eligible_for_split": eligible}


def run(args):
    splits = {}
    if args.split_manifest:
        declared = json.loads(args.split_manifest.read_text())
        if declared.get("approved") is not True or not declared.get("reviewer", "").strip():
            raise ValueError("Dataset split requires an explicit approved source and reviewer")
        splits = verify_split((row["product_id"], row["split"]) for row in declared["assignments"])
    evidence = {}
    if args.evidence_manifest:
        root = args.evidence_manifest.parent
        for row in json.loads(args.evidence_manifest.read_text())["reviews"]:
            geometry, review = root / row["geometry"], root / row["review"]
            digest = file_sha(geometry / "manifest.json")
            if digest in evidence:
                raise ValueError("Duplicate physical review entry for the same geometry")
            evidence[digest] = geometry, review
    passed, failed = [], []
    for root in args.packages:
        try:
            passed.append(verify_package(root, args.data, splits, evidence))
        except (OSError, ValueError, KeyError, TypeError) as error:
            failed.append({"package": str(root), "reason": str(error)})
    labels = {str(visible): product_label({v: "NG" if i < visible else "OK"
                                         for i, v in enumerate(VIEWS)}) for visible in range(6)}
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "dataset_label_validation.json",
               {"real_packages_submitted": len(args.packages), "real_packages_verified": len(passed),
                "dataset_eligible": sum(row["eligible_for_split"] for row in passed),
                "approved_split_manifest_supplied": args.split_manifest is not None,
                "synthetic_policy_truth_table": labels, "packages": passed, "failures": failed})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split-manifest", type=Path)
    p.add_argument("--evidence-manifest", type=Path)
    p.add_argument("--packages", type=Path, nargs="*", default=[])
    args = p.parse_args()
    if args.data.resolve() in (args.output.resolve(), *args.output.resolve().parents):
        p.error("Output must be outside source data")
    run(args)
