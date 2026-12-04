"""Cache original-resolution VGGT and MASt3R observations for every Real-IAD class."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiveview.data import inventory, load_product
from fiveview.diagnostics import model_identity, validate_cameras
from fiveview.experiment import resumable_run
from fiveview.models import MASt3RMatching, VGGTGeometry
from fiveview.output import write_json
from fiveview.roi import file_sha
from fiveview.types import VIEWS

ANCHOR = "C2"


def case_manifest(root):
    products, observed, _ = inventory(root)
    cases = {}
    for product in products:
        if product.code == "OK":
            cases.setdefault(product.item, product)
    return cases, observed


def cache_matches(matcher, images, case, state, manifest, anchor):
    index = VIEWS.index(anchor)
    for target, view in enumerate(VIEWS):
        if view == anchor or view in state["artifacts"]:
            continue
        matches = matcher.match(images[index], images[target])
        path = case / f"{anchor}-{view}-matches.npz"
        np.savez_compressed(path, first_xy=matches.first_xy, second_xy=matches.second_xy)
        state["artifacts"][view] = {"file": path.name, "sha256": file_sha(path),
                                    "preprocessing": matcher.last_preprocessing}
        write_json(manifest, state)


def cache_geometry(model, images, case, state):
    cameras = model.infer(images)
    validate_cameras(cameras, images)
    for view, camera in zip(VIEWS, cameras, strict=True):
        path = case / f"{view}-geometry.npz"
        np.savez_compressed(path, intrinsic=camera.intrinsic, extrinsic=camera.extrinsic,
                            depth=camera.depth, confidence=camera.confidence)
        state["artifacts"][view] = {"file": path.name, "sha256": file_sha(path)}


@resumable_run
def run(args):
    torch.set_num_threads(4)
    cases, observed = case_manifest(args.data)
    if args.items:
        unknown = set(args.items) - cases.keys()
        if unknown:
            raise ValueError(f"No complete normal capture for: {sorted(unknown)}")
        cases = {item: cases[item] for item in args.items}
    if args.phase == "geometry":
        name, size, backend = "vggt", 224, VGGTGeometry
        weights = args.models / "weights/vggt/model.pt"
    else:
        name, size, backend = "mast3r", args.match_size, MASt3RMatching
        weights = args.models / "weights/mast3r"
    source = args.models / "third_party" / name
    identity = model_identity(source, weights)
    model = None
    for item, product in cases.items():
        case = args.output / item / "models"
        case.mkdir(parents=True, exist_ok=True)
        manifest = case / f"{args.phase}.json"
        expected = {"source_id": product.source_id, "anchor": args.anchor, "size": size,
                    "model": identity, "observed_codes": sorted(observed[item]),
                    "input_sha256": {capture.view: file_sha(capture.image) for capture in product.captures}}
        state = json.loads(manifest.read_text()) if manifest.exists() else {"identity": expected, "artifacts": {}}
        if state["identity"] != expected:
            raise ValueError(f"{item}: model inputs changed")
        for record in state["artifacts"].values():
            if file_sha(case / record["file"]) != record["sha256"]:
                raise ValueError(f"{item}: cached model artifact changed")
        if len(state["artifacts"]) < (5 if args.phase == "geometry" else 4):
            if model is None:
                model = backend(source, weights, size)
            images = load_product(product, {})[0]
            if args.phase == "geometry":
                cache_geometry(model, images, case, state)
            else:
                cache_matches(model, images, case, state, manifest, args.anchor)
            write_json(manifest, state)
        print(f"{args.phase} {item} {product.source_id}", flush=True)
    write_json(args.output / f"{args.phase}-coverage.json",
               {"anchor": args.anchor, "classes": {item: p.source_id for item, p in cases.items()}, "model": identity})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("geometry", "match"))
    parser.add_argument("--match-size", type=int, choices=(256, 512), default=256)
    parser.add_argument("--anchor", choices=VIEWS, default=ANCHOR)
    parser.add_argument("--items", nargs="+")
    for name in ("data", "models", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
