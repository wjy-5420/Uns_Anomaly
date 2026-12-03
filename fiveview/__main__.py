import argparse
from collections import Counter
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic
import tomllib

import numpy as np
from PIL import Image

from .anomalyany_cpu import (
    AnomalyAnyCPU,
    REVISION as ANOMALYANY_REVISION,
    native_region,
    needs_clip_loss,
    validate_edit_input,
)
from .output import png, write_json
from .data import inventory, load_product
from .geometry import registration_metrics
from .diagnostics import model_identity, save_diagnostic, validate_cameras
from .models import MASt3RMatching, VGGTGeometry
from .pipeline import run
from .split import assign
from .types import Capture, Product, VIEWS


def check_output(args):
    if args.output is None:
        return
    output = args.output.resolve()
    if args.data_root is not None and not args.images:
        if args.data_root.resolve() in (output, *output.parents):
            raise ValueError("Output must be outside original data")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")


def input_identity(args, product, images):
    return {"source_id": None if args.images else product.source_id,
            "input_mode": "ordered_images" if args.images else "realiad",
            "views": [c.view for c in product.captures[:len(images)]],
            "inputs": [{"view": c.view, "image": str(c.image.resolve()),
                        "image_sha256": hashlib.sha256(c.image.read_bytes()).hexdigest(),
                        "height": int(image.shape[0]), "width": int(image.shape[1])}
                       for c, image in zip(product.captures, images)]}


def probe_input(args):
    import torch

    if torch.version.cuda is not None:
        raise ValueError("Install the locked CPU-only PyTorch wheel")
    if args.threads < 1:
        raise ValueError("Threads must be positive")
    torch.set_num_threads(args.threads)
    check_output(args)
    if args.images:
        minimum = 1 if getattr(args, "model", None) == "anomalyany" else 2
        if not minimum <= len(args.images) <= (1 if minimum == 1 else 5):
            raise ValueError("Provide one image for AnomalyAny or 2–5 ordered images for geometry/matching")
        if args.source_id is not None:
            raise ValueError("--source-id selects Real-IAD products and cannot be used with --images")
        captures = tuple(Capture(view, path, None) for view, path in zip(VIEWS, args.images))
        product = Product("object", "0000", "OK", "00000000000000", captures)
        images = []
        for path in args.images:
            with Image.open(path) as raster:
                images.append(np.asarray(raster.convert("RGB")))
        return product, images, torch.__version__
    if args.data_root is None:
        raise ValueError("Provide --images, --data-root or REALIAD_DATA_ROOT")
    if args.source_id is not None:
        from .roi import product_input
        product,images=product_input(args.data_root,args.source_id)
        return product,images[:args.views],torch.__version__
    products, _, _ = inventory(args.data_root)
    product = next((p for p in products if p.code == "OK" and (
        args.source_id is None or p.source_id == args.source_id)), None)
    if product is None:
        raise ValueError("No requested normal product with complete C1–C5")
    return product, load_product(product, {})[0][:args.views], torch.__version__


def probe(args):
    product, images, version = probe_input(args)
    if args.source is None or args.weights is None:
        raise ValueError("Provide official local --source and --weights")
    result = {"mode": "real_model_probe", "model": args.model, "device": "cpu",
              "torch": version, **input_identity(args, product, images)}
    started = monotonic()
    if args.model == "anomalyany":
        result.update(input_identity(args, product, images[:1]))
        return probe_appearance(args, product, images[0], result, started)
    cameras, pairs = [], []
    if args.model == "vggt":
        size = args.size if args.size is not None else 518
        cameras = VGGTGeometry(args.source, args.weights, size).infer(images)
        validate_cameras(cameras, images)
        result["depth_shapes"] = [list(c.depth.shape) for c in cameras]
    else:
        size = args.size if args.size is not None else 512
        with redirect_stdout(sys.stderr):
            matcher = MASt3RMatching(args.source, args.weights, size)
        counts = []
        for index, target in enumerate(images[1:], 1):
            matches = matcher.match(images[0], target)
            if len(matches.first_xy) == 0:
                raise ValueError("No valid MASt3R matches")
            counts.append(len(matches.first_xy))
            pairs.append((product.captures[index].view, matches, matcher.last_preprocessing))
        result.update(matches=counts, matching_filter="reciprocal dot NN; model border 3px; finite original bounds")
    result.update(size=size, seconds=round(monotonic() - started, 2))
    result.update(model_identity(args.source, args.weights))
    if args.output is not None:
        save_diagnostic(args.output, result, cameras=cameras, pairs=pairs)
    return result


def probe_appearance(args, product, image, result, started):
    if None in (args.clip_weights, args.mask, args.output, args.token_index):
        raise ValueError("AnomalyAny requires --clip-weights, --mask, --output and --token-index")
    if args.token_index < 1:
        raise ValueError("Token index must point to a prompt token after BOS")
    output = args.output.resolve()
    with Image.open(args.mask) as raster:
        mask = np.asarray(raster.convert("L")) > 0
    if mask.shape != image.shape[:2] or not mask.any():
        raise ValueError("Mask must be nonempty and match the C1 source size")
    guide = None
    if args.guide_image is not None:
        with Image.open(args.guide_image) as raster:
            guide = np.asarray(raster.convert("RGB"))
        if guide.shape != image.shape or np.any(guide[~mask] != image[~mask]):
            raise ValueError("Appearance guide must match the original outside the mask")
    item = product.item.replace("_", " ")
    normal = args.normal_prompt or f"a photo of a {item}"
    prompt = args.prompt or f"{normal} with a scratch"
    detailed = args.detailed_prompt or f"{normal} with a visible abrasion on its surface"
    size = 128 if args.size is None else args.size
    clip_loss = needs_clip_loss(args.steps, args.edit_fraction)
    height, width = mask.shape
    bounds = native_region(mask, size) if args.native_region else (0, 0, width, height)
    left, top, right, bottom = bounds
    region = np.s_[top:bottom, left:right]
    validate_edit_input(image[region], mask[region], size, args.steps, args.edit_fraction,
                        None if guide is None else guide[region])
    with redirect_stdout(sys.stderr):
        editor = AnomalyAnyCPU(args.source, args.weights, args.clip_weights,
                               variant=args.variant, iterations=args.refinement_iterations,
                               use_clip_loss=clip_loss)
        edited_region = editor.edit(image[region], mask[region], prompt=prompt, normal_prompt=normal,
                                    detailed_prompt=detailed, token_index=args.token_index,
                                    size=size, steps=args.steps, seed=args.seed,
                                    edit_fraction=args.edit_fraction,
                                    guide_image=None if guide is None else guide[region])
    edited = image.copy()
    edited[region] = edited_region
    changed = np.max(np.abs(edited.astype(np.int16) - image.astype(np.int16)), axis=2) >= 2
    if not changed.any() or np.any(edited[~mask] != image[~mask]):
        raise ValueError("Appearance probe failed pixel support checks")
    report = {**result, "view": "C1", "revision": ANOMALYANY_REVISION,
            "eligible_for_final_dataset": False, "size": size,
            "native_region": args.native_region, "region_xyxy": list(bounds),
            "rgb_resampled": (right - left, bottom - top) != (size, size),
            "steps": args.steps, "refinement_iterations": args.refinement_iterations,
            "edit_fraction": args.edit_fraction,
            "clip_image_guidance": clip_loss,
            "guide_image": str(args.guide_image) if guide is not None else None,
            "seed": args.seed, "prompt": prompt, "detailed_prompt": detailed,
            "normal_prompt": normal,
            "token_index": args.token_index, "checkpoint_variant": args.variant,
            "width": image.shape[1], "height": image.shape[0],
            "changed_pixels": int(changed.sum()), "guidance_pixels": int(mask.sum()),
            "output": str(output), "seconds": round(monotonic() - started, 2)}
    report["checkpoint"] = model_identity(args.source, args.weights)
    with args.clip_weights.open("rb") as checkpoint:
        report["clip_weights_sha256"] = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    png(output / "image.png", edited)
    png(output / "guidance-mask.png", mask.astype(np.uint8) * 255)
    write_json(output / "probe.json", report)
    return report


def register(args):
    product, images, version = probe_input(args)
    views = [c.view for c in product.captures[:len(images)]]
    if args.anchor_view not in views:
        raise ValueError('Anchor view is not among the selected input images')
    anchor_index = views.index(args.anchor_view)
    started = monotonic()
    cameras = VGGTGeometry(args.vggt_source, args.vggt_weights, args.vggt_size).infer(images)
    validate_cameras(cameras, images)
    with redirect_stdout(sys.stderr):
        matcher = MASt3RMatching(args.mast3r_source, args.mast3r_weights, args.mast3r_size)
    results, pairs = {}, []
    for index, target in enumerate(images):
        if index == anchor_index:
            continue
        matches = matcher.match(images[anchor_index], target)
        pairs.append((product.captures[index].view, matches, matcher.last_preprocessing))
        metrics = registration_metrics(cameras[anchor_index], cameras[index], matches)
        median = metrics["median_reprojection_error_px"]
        metrics["passes_diagnostic_thresholds"] = (
            metrics["reprojectable_matches"] >= args.min_matches
            and median is not None and median <= args.max_median_error
        )
        results[product.captures[index].view] = metrics
    report = {"mode": "real_model_registration_diagnostic", **input_identity(args, product, images),
            "device": "cpu", "torch": version, "anchor_view": args.anchor_view, "results": results,
            "min_matches": args.min_matches, "max_median_error_px": args.max_median_error,
            "seconds": round(monotonic() - started, 2),
            "models": {"vggt": model_identity(args.vggt_source, args.vggt_weights),
                       "mast3r": model_identity(args.mast3r_source, args.mast3r_weights)}}
    if args.output is not None:
        save_diagnostic(args.output, report, cameras=cameras, pairs=pairs)
        from .registration import reprojection_overlay
        for view, matches, _ in pairs:
            index = views.index(view)
            png(args.output / f'{args.anchor_view}-{view}-reprojection.png',
                reprojection_overlay(images[index], cameras[anchor_index], cameras[index], matches,
                                     f'{args.anchor_view}-{view}: green=match red=projection'))
    return report


def main():
    parser = argparse.ArgumentParser(description="Real-IAD five-view dataset foundation")
    subcommands = parser.add_subparsers(dest="command", required=True)
    commands = {name: subcommands.add_parser(name) for name in ("inventory", "plan", "generate", "probe", "register", "preview", "roi", "surface")}
    for command in commands.values():
        command.add_argument("--data-root", type=Path, default=os.getenv("REALIAD_DATA_ROOT"))
    for name in ("plan", "generate"):
        commands[name].add_argument("--config", type=Path, required=True)
    generate = commands["generate"]
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--mode", choices=["mock", "real"], required=True)
    generate.add_argument("--limit-products", type=int)
    generate.add_argument("--split-plan", type=Path)
    model = commands["probe"]
    model.add_argument("--model", choices=["vggt", "mast3r", "anomalyany"], required=True)
    model.add_argument("--source", type=Path)
    model.add_argument("--weights", type=Path)
    model.add_argument("--size", type=int)
    model.add_argument("--native-region", action="store_true")
    model.add_argument("--clip-weights", type=Path)
    model.add_argument("--mask", type=Path)
    model.add_argument("--guide-image", type=Path)
    model.add_argument("--output", type=Path)
    model.add_argument("--variant")
    model.add_argument("--steps", type=int, default=8)
    model.add_argument("--edit-fraction", type=float, default=0.5)
    model.add_argument("--refinement-iterations", type=int, default=1)
    model.add_argument("--seed", type=int, default=42)
    model.add_argument("--prompt")
    model.add_argument("--normal-prompt")
    model.add_argument("--detailed-prompt")
    model.add_argument("--token-index", type=int)
    registration = commands["register"]
    registration.add_argument("--output", type=Path)
    for command in (model, registration):
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--views", type=int, choices=range(2, 6), default=5)
        command.add_argument("--source-id")
        command.add_argument("--images", type=Path, nargs="+",
                             help="Ordered RGB inputs: one for AnomalyAny; 2–5 for VGGT/MASt3R/register. Overrides data root; --views applies only to Real-IAD")
    for name, size in (("vggt", 224), ("mast3r", 512)):
        registration.add_argument(f"--{name}-source", type=Path, required=True)
        registration.add_argument(f"--{name}-weights", type=Path, required=True)
        registration.add_argument(f"--{name}-size", type=int, default=size)
    registration.add_argument("--min-matches", type=int, default=16)
    registration.add_argument("--max-median-error", type=float, default=8.0)
    registration.add_argument('--anchor-view', choices=['C1','C2','C3','C4','C5'], default='C1')
    preview = commands["preview"]
    for name in ("source", "weights", "clip-weights", "output"):
        preview.add_argument(f"--{name}", type=Path, required=True)
    preview.add_argument("--variant", default="fp16")
    preview.add_argument("--products", type=int, default=10)
    preview.add_argument("--size", type=int, default=128)
    preview.add_argument("--crop-size", type=int, default=256)
    preview.add_argument("--steps", type=int, default=4)
    preview.add_argument("--edit-fraction", type=float, default=0.25)
    preview.add_argument("--seed", type=int, default=42)
    preview.add_argument("--threads", type=int, default=4)
    preview.add_argument("--resume", action="store_true")
    preview.add_argument("--eraser-hs-policy", choices=["legacy", "narrow", "preserve", "adaptive"],
                         default="legacy", help="Eraser HS only. Select adaptive for E13.")
    preview.add_argument("--eraser-hs-calibration", type=Path,
                         help="Calibration JSON required for nonlegacy policies and their resume runs.")
    preview.add_argument("--foreground-policy", choices=["border", "dark"],
                         help="Default: estimate border background; resume keeps the saved policy")
    preview.add_argument("--max-new-products", type=int,
                         help="Limit newly processed products in this invocation; use --resume for the next batch")
    roi = commands['roi']
    roi.add_argument('--roi-config', type=Path, required=True)
    roi.add_argument('--source-id', required=True)
    roi.add_argument('--output', type=Path, required=True)
    surface = commands['surface']
    surface.add_argument('--source-id', required=True)
    surface.add_argument('--roi-config', type=Path, required=True)
    surface.add_argument('--registration', type=Path, required=True)
    surface.add_argument('--output', type=Path, required=True)
    surface.add_argument('--defect-id', required=True)
    surface.add_argument('--defect-code', choices=['AK','BX','CH','HS','PS','QS','YW','ZW'], default='HS')
    surface.add_argument('--radius', type=int, default=12)
    surface.add_argument('--refine-pose', action='store_true')
    surface.add_argument('--generate', action='store_true')
    surface.add_argument('--projection-review', type=Path,
                         help='Recorded surface/visibility review bound to registration, ROI and mask hashes')
    surface.add_argument('--source', type=Path)
    surface.add_argument('--weights', type=Path)
    surface.add_argument('--clip-weights', type=Path)
    surface.add_argument('--variant', default='fp16')
    surface.add_argument('--normal-prompt')
    surface.add_argument('--prompt')
    surface.add_argument('--defect-word', default='scratch')
    surface.add_argument('--seed', type=int, default=42)
    surface.add_argument('--size', type=int, default=128)
    surface.add_argument('--steps', type=int, default=4)
    surface.add_argument('--edit-fraction', type=float, default=.5)
    surface.add_argument('--threads', type=int, default=4)
    surface.add_argument('--landmark-plan', type=Path,
                         help='Explicit landmark-based partial generation instead of full surface validation')
    surface.add_argument('--mast3r-source', type=Path)
    surface.add_argument('--mast3r-weights', type=Path)
    surface.add_argument('--vggt-source', type=Path)
    surface.add_argument('--vggt-weights', type=Path)
    surface.add_argument('--resume-landmark',action='store_true',
                         help='Resume generation from a hash-checked landmark manifest and masks')
    surface.add_argument('--pair-cache', type=Path, help='Reuse pair cameras for the same verified images')
    args = parser.parse_args()
    try:
        if args.command == "probe":
            report = probe(args)
        elif args.command == "register":
            report = register(args)
        elif args.command == "preview":
            from .preview import run_preview
            report = run_preview(args)
        elif args.command == 'roi':
            from .roi import run_roi
            report = run_roi(args)
        elif args.command == 'surface':
            from .surface import run_surface
            if args.landmark_plan:
                from .landmark import run_landmark
                report = run_landmark(args)
            else:
                report = run_surface(args)
        elif args.data_root is None:
            parser.error("Provide --data-root or REALIAD_DATA_ROOT")
        elif args.command == "inventory":
            _, _, report = inventory(args.data_root)
        else:
            with args.config.open("rb") as config_file:
                config = tomllib.load(config_file)
            if args.command == "plan":
                products, _, _ = inventory(args.data_root)
                groups = assign(products, config["seed"], config["split_weights"])
                capacity = Counter(
                    (groups[p.split_key], p.item, "normal" if p.code == "OK" else "defective")
                    for p in products
                )
                report = {
                    "seed": config["seed"], "split_weights": config["split_weights"],
                    "source_splits": groups,
                    "capture_sets": {"/".join(key): n for key, n in sorted(capacity.items())},
                }
            else:
                frozen = None
                if args.split_plan is not None:
                    frozen = json.loads(args.split_plan.read_text(encoding="utf-8"))["source_splits"]
                report = run(args.data_root, args.output, config, args.mode, args.limit_products, frozen)
    except (ValueError, NotImplementedError, OSError, RuntimeError, ImportError, KeyError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 3 if args.command == 'surface' and report['status'] == 'blocked' else 0


if __name__ == "__main__":
    raise SystemExit(main())
