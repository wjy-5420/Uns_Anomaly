"""Severe, independent-view AnomalyAny previews, separate from dataset export."""
from collections import Counter
from contextlib import redirect_stdout
import hashlib
from pathlib import Path
import sys
import json
from time import monotonic

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_fill_holes, distance_transform_edt, label

from .anomalyany_cpu import AnomalyAnyCPU, native_region, needs_clip_loss
from .data import inventory, load_product
from .diagnostics import model_identity
from .output import png, write_json
from .split import stable_seed
from .scratch import adaptive_scratch_surface, narrow_scratch_guide, preserve_scratch_surface, scratch_calibration

TYPES = {
    "HS": ("scratch", "scratches"), "ZW": ("stain", "stain"),
    "CH": ("abrasion", "abrasion"), "PS": ("damage", "damage"),
    "YW": ("foreign material", "debris"),
}


def select_products(products, observed, count):
    selected, items, usage = [], set(), Counter()
    for product in products:
        available = set(TYPES) & observed.get(product.item, set())
        if product.code != "OK" or product.item in items or not available:
            continue
        code = min(available, key=lambda c: (usage[c], list(TYPES).index(c)))
        selected.append((product, code))
        items.add(product.item)
        usage[code] += 1
        if len(selected) == count:
            return selected
    raise ValueError(f"Need {count} distinct normal items with observed appearance defect types")


def severe_guide(image, code, seed, crop_size=256, foreground_policy="border"):
    """A conspicuous 2D guide in a heuristic foreground region, not a calibrated surface."""
    if code not in TYPES:
        raise ValueError("Preview supports observed HS/ZW/CH/PS/YW appearance guides")
    height, width = image.shape[:2]
    if foreground_policy == "dark":
        # Preserve already generated previews from the initial white-background heuristic.
        foreground = np.min(image, axis=2) < 220
    elif foreground_policy == "border":
        border = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
        background = np.median(border, axis=0)
        foreground = np.max(np.abs(image.astype(float) - background), axis=2) > 30
    else:
        raise ValueError("Unknown foreground policy")
    foreground[[0, -1], :] = False
    foreground[:, [0, -1]] = False
    components, count = label(foreground)
    if not count:
        raise ValueError("No product foreground found against the image background")
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    surface = binary_fill_holes(components == sizes.argmax())
    distance = distance_transform_edt(surface)
    cy, cx = np.unravel_index(distance.argmax(), distance.shape)
    radius = int(min(crop_size * 0.36, distance[cy, cx] * 0.85))
    if radius < 12:
        raise ValueError("Product region too thin for a severe preview guide")
    y, x = np.indices((height, width))
    mask = ((x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2) & surface
    rng = np.random.default_rng(seed)
    guide = image.copy()
    bright = np.mean(image[mask]) < 125
    contrast = (210, 205, 190) if bright else (35, 25, 20)
    raster = Image.fromarray(guide)
    draw = ImageDraw.Draw(raster)
    if code in ("HS", "CH"):
        for offset in np.linspace(-0.42, 0.42, 5 if code == "HS" else 13):
            points = [(int(cx - radius * 0.8 + k * radius * 0.4),
                       int(cy + offset * radius + (k - 2) * radius * 0.13
                           + rng.uniform(-0.08, 0.08) * radius)) for k in range(5)]
            draw.line(points, fill=contrast, width=max(3, radius // (10 if code == "HS" else 18)))
    else:
        vertices = [(int(cx + np.cos(t) * radius * rng.uniform(0.65, 0.96)),
                     int(cy + np.sin(t) * radius * rng.uniform(0.65, 0.96)))
                    for t in np.linspace(0, 2 * np.pi, 19, endpoint=False)]
        color = (110, 51, 22) if code == "ZW" else contrast
        draw.polygon(vertices, fill=color)
        if code in ("YW", "PS"):
            draw.line(vertices + [vertices[0]], fill=(170, 155, 130), width=max(2, radius // 15))
    guide[mask] = np.asarray(raster)[mask]
    return mask, guide, native_region(mask, crop_size)


def token_index(tokenizer, prompt, word):
    ids, needle = tokenizer(prompt)["input_ids"], tokenizer(word, add_special_tokens=False)["input_ids"]
    for index in range(1, len(ids) - len(needle)):
        if ids[index:index + len(needle)] == needle:
            return index
    raise ValueError(f"Could not identify defect token {word!r}")


def contact_sheet(rows, destination, title):
    """Five ordered views, with original-pixel edit locations and generated crop insets."""
    tile, header, zoom = 320, 64, 160
    height = header + tile + zoom + 24
    sheet = Image.new("RGB", (tile * 5, height), "#f1f3f5")
    draw = ImageDraw.Draw(sheet)
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(font_path), 16) if font_path.exists() else ImageFont.load_default()
    draw.text((12, 8), title, fill="black", font=font)
    draw.text((12, 32), "AnomalyAny + severe 2D guide | independent views | consistency unverified", fill="#555555", font=font)
    for index, row in enumerate(rows):
        with Image.open(destination / row["image"]) as raster:
            image = raster.convert("RGB")
        left, top, right, bottom = row["region_xyxy"]
        displayed = image.resize((tile, tile), Image.Resampling.LANCZOS)
        box = [left * tile / image.width, top * tile / image.height,
               right * tile / image.width, bottom * tile / image.height]
        ImageDraw.Draw(displayed).rectangle(box, outline="#e34b39", width=2)
        sheet.paste(displayed, (index * tile, header))
        sheet.paste(image.crop((left, top, right, bottom)).resize((zoom, zoom)),
                    (index * tile + (tile - zoom) // 2, header + tile))
        draw.text((index * tile + 8, header + tile + zoom + 2),
                  f"{row['view']} | edited region enlarged", fill="black", font=font)
    return sheet


def _run_preview(args):
    import torch

    if args.data_root is None:
        raise ValueError("Provide --data-root or REALIAD_DATA_ROOT")
    if args.products < 1 or args.threads < 1:
        raise ValueError("Products and threads must be positive")
    if args.size < 64 or args.size % 64 or args.crop_size < args.size or args.crop_size % 64:
        raise ValueError("Size/crop-size must be multiples of 64, crop-size >= size")
    if args.steps < 2 or not 0 < args.edit_fraction <= 1 or int(args.steps * args.edit_fraction) < 1:
        raise ValueError("Select at least one valid denoising step")
    torch.set_num_threads(args.threads)
    root, output = args.data_root.resolve(), args.output.resolve()
    if root in (output, *output.parents):
        raise ValueError("Output must be outside original data")
    resume = getattr(args, "resume", False)
    batch_limit = getattr(args, "max_new_products", None)
    if batch_limit is not None and batch_limit < 1:
        raise ValueError("Max new products must be positive")
    if output.exists() and not resume:
        raise FileExistsError(f"Output already exists: {output}")
    if resume and not (output / "run.json").is_file():
        raise ValueError("Resume requires an existing preview run.json")
    policy = getattr(args, "eraser_hs_policy", "legacy")
    if policy not in ("legacy", "narrow", "preserve", "adaptive"):
        raise ValueError("Unknown eraser HS policy")
    calibration = None
    if policy != "legacy":
        calibration_path = getattr(args, "eraser_hs_calibration", None)
        if calibration_path is None:
            raise ValueError("Nonlegacy HS policy requires a calibration manifest")
        raw = Path(calibration_path).read_bytes()
        typical, cap = scratch_calibration(json.loads(raw)["reference"])
        calibration = hashlib.sha256(raw).hexdigest()
    previous = json.loads((output / "run.json").read_text(encoding="utf-8")) if resume else {}
    if resume and (previous.get("eraser_hs_policy", "legacy") != policy
                   or previous.get("eraser_hs_calibration_sha256") != calibration):
        raise ValueError("Resume HS policy/calibration differs")
    foreground_policy = getattr(args, "foreground_policy", None) or previous.get(
        "foreground_policy", "dark" if resume else "border")
    print("Scanning normal product sets...", file=sys.stderr, flush=True)
    products, observed, _ = inventory(root)
    selected = select_products(products, observed, args.products)
    started = monotonic()
    print("Verifying local checkpoint checksums...", file=sys.stderr, flush=True)
    report = {"mode": "real_model_independent_view_preview", "status": "running",
              "eligible_for_final_dataset": False, "multiview_consistency_verified": False,
              "method": "AnomalyAny refines severe procedural 2D appearance guides per view",
              "source_root": str(root), "size": args.size, "crop_size": args.crop_size,
              "device": "cpu", "torch": torch.__version__, "refinement_iterations": 1,
              "variant": args.variant, "requested_products": args.products,
              "foreground_policy": foreground_policy,
              "steps": args.steps, "edit_fraction": args.edit_fraction, "seed": args.seed,
              "checkpoint": model_identity(args.source, args.weights),
              "clip_weights_sha256": model_identity(args.source, args.clip_weights)["weights_sha256"],
              "products": [], "generated_images": 0}
    report.update(eraser_hs_policy=policy, eraser_hs_calibration_sha256=calibration)
    saved = {}
    if resume:
        for key in ("mode", "source_root", "size", "crop_size", "steps", "edit_fraction", "seed",
                    "checkpoint", "clip_weights_sha256", "variant", "requested_products", "foreground_policy"):
            if key in previous and previous[key] != report[key]:
                raise ValueError(f"Resume configuration/checkpoint differs: {key}")
        for product, code in selected:
            metadata = output / product.item / "product.json"
            if not metadata.exists():
                continue
            record = json.loads(metadata.read_text(encoding="utf-8"))
            if record["source_id"] != product.source_id or record["code"] != code:
                raise ValueError("Resume input IDs or observed defect types changed")
            saved[product.item] = record
            report["products"].append(record)
            report["generated_images"] += len(record["views"])
    else:
        output.mkdir(parents=True)
    write_json(output / "run.json", report)
    print("Checking saved views and generating remaining previews...", file=sys.stderr, flush=True)
    sheets, editor, new_products = [], None, 0
    for product, code in selected:
        description, word = TYPES[code]
        normal = f"a photo of a {product.item.replace('_', ' ')}"
        prompt = f"{normal} with severe large {word}"
        record = saved.get(product.item)
        if record is not None and (record["prompt"] != prompt or record["normal_prompt"] != normal):
            raise ValueError("Resume prompts differ from the saved preview")
        complete = record is not None and len(record["views"]) == 5
        if not complete:
            if batch_limit is not None and new_products >= batch_limit:
                continue
            new_products += 1
            if editor is None:
                with redirect_stdout(sys.stderr):
                    editor = AnomalyAnyCPU(args.source, args.weights, args.clip_weights, variant=args.variant,
                        iterations=1, use_clip_loss=needs_clip_loss(args.steps, args.edit_fraction),
                        release_text_encoder=False)
        index = record["token_index"] if record else token_index(editor.pipeline.tokenizer, prompt, word)
        if record is None:
            record = {"source_id": product.source_id, "item": product.item, "code": code,
                  "type": description, "observed_source_codes": sorted(observed[product.item]),
                  "prompt": prompt, "normal_prompt": normal, "token_index": index, "views": []}
            report["products"].append(record)
        existing_rows = {row["view"]: row for row in record["views"]}
        if len(existing_rows) != len(record["views"]) or set(existing_rows) - {c.view for c in product.captures}:
            raise ValueError("Invalid saved preview view IDs")
        images = load_product(product, {})[0]
        for capture, image in zip(product.captures, images, strict=True):
            seed = stable_seed(args.seed, product.source_id, capture.view)
            mask, guide, bounds = severe_guide(image, code, seed, args.crop_size, foreground_policy)
            hs_policy = policy if product.item == "eraser" and code == "HS" else "legacy"
            if hs_policy != "legacy":
                mask, guide = narrow_scratch_guide(image, mask, seed, typical)
            left, top, right, bottom = bounds
            region = np.s_[top:bottom, left:right]
            base = Path(product.item) / capture.view
            if capture.view in existing_rows:
                row = existing_rows[capture.view]
                if (row.get("eraser_hs_policy", "legacy") != hs_policy
                        or row["image"] != (base / "image.png").as_posix() or row["seed"] != seed
                        or row["region_xyxy"] != list(bounds)):
                    raise ValueError("Saved preview coordinates or seed changed")
                with Image.open(output / base / "image.png") as raster:
                    edited = np.asarray(raster.convert("RGB"))
                with Image.open(output / base / "guidance-mask.png") as raster:
                    saved_mask = np.asarray(raster.convert("L")) > 0
                with Image.open(output / base / "guide.png") as raster:
                    saved_guide = np.asarray(raster.convert("RGB"))
                if (edited.shape != image.shape or not np.array_equal(saved_mask, mask)
                        or not np.array_equal(saved_guide, guide)
                        or np.any(edited[~mask] != image[~mask])
                        or not np.any(np.abs(edited.astype(np.int16) - image.astype(np.int16)) >= 2)):
                    raise ValueError("Saved preview failed source/mask/pixel validation")
                continue
            with redirect_stdout(sys.stderr):
                edited_region = editor.edit(image[region], mask[region], prompt=prompt,
                    normal_prompt=normal, detailed_prompt=prompt, token_index=index,
                    size=args.size, steps=args.steps, seed=seed, edit_fraction=args.edit_fraction,
                    guide_image=guide[region])
            edited = image.copy()
            edited[region] = edited_region
            if hs_policy == "adaptive":
                edited, _ = adaptive_scratch_surface(image, edited, guide, mask, luminance_cap=cap)
            elif hs_policy == "preserve":
                edited, _ = preserve_scratch_surface(image, edited, guide, mask, luminance_cap=cap)
            delta = np.max(np.abs(edited.astype(np.int16) - image.astype(np.int16)), axis=2)
            if not (delta >= 2).any() or np.any(delta[~mask]):
                raise ValueError(f"Preview pixel support check failed: {product.item}/{capture.view}")
            png(output / base / "image.png", edited)
            png(output / base / "guidance-mask.png", mask.astype(np.uint8) * 255)
            png(output / base / "guide.png", guide)
            row = {"view": capture.view, "eraser_hs_policy": hs_policy, "image": (base / "image.png").as_posix(),
                   "guidance_mask": (base / "guidance-mask.png").as_posix(),
                   "guide_image": (base / "guide.png").as_posix(),
                   "width": int(image.shape[1]), "height": int(image.shape[0]),
                   "rgb_resampled": args.crop_size != args.size,
                   "source_image": str(capture.image), "region_xyxy": list(bounds), "seed": seed,
                   "changed_pixels": int((delta >= 2).sum()), "guidance_pixels": int(mask.sum()),
                   "mean_max_channel_delta_in_guide": float(delta[mask].mean())}
            record["views"].append(row)
            report["generated_images"] += 1
            write_json(output / product.item / "product.json", record)
            write_json(output / "run.json", report)
            print(f"[{report['generated_images']}/{args.products * 5}] {product.item} {code} {capture.view}",
                  file=sys.stderr, flush=True)
        record["views"].sort(key=lambda row: row["view"])
        sheet = contact_sheet(record["views"], output, f"{product.item} | {code}: severe {description}")
        sheet.save(output / f"{product.item}-five-views.jpg", quality=94)
        sheets.append(sheet)
        write_json(output / "run.json", report)
    overview = Image.new("RGB", (sheets[0].width, sum(s.height for s in sheets)), "white")
    offset = 0
    for sheet in sheets:
        overview.paste(sheet, (0, offset))
        offset += sheet.height
    overview.save(output / "overview.jpg", quality=92)
    complete = len(report["products"]) == args.products and all(len(p["views"]) == 5 for p in report["products"])
    duration = round(monotonic() - started, 2)
    report.update(status="complete" if complete else "partial",
                  last_invocation_seconds=duration, seconds=round(previous.get("seconds", 0) + duration, 2),
                  new_products_this_invocation=new_products, overview="overview.jpg")
    write_json(output / "run.json", report)
    return report


def run_preview(args):
    existed = args.output.exists()
    progress = args.output / "run.json"
    previous_mtime = progress.stat().st_mtime_ns if progress.exists() else None
    try:
        return _run_preview(args)
    except Exception as exc:
        if progress.is_file() and (not existed or progress.stat().st_mtime_ns != previous_mtime):
            report = json.loads(progress.read_text(encoding="utf-8"))
            report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            write_json(progress, report)
        raise
