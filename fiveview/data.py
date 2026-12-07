"""Read-only Real-IAD inventory and reversible work coordinates."""
from collections import Counter, defaultdict
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .types import CODES, VIEWS, Capture, Product, Rejected

FILENAME = re.compile(
    r"(?P<item>.+?)_+(?P<serial>\d+)_(?P<status>OK|NG)(?:_(?P<code>[A-Z]{2}))?"
    r"_(?P<view>C[1-5])_(?P<timestamp>\d{14})\.jpg", re.IGNORECASE
)


# MV Release v2 filename_class_resolution.csv: approved filename priority.
RESOLVED_CODES = {
    ("fire_hood", "0131", "20230928162107", "HS", "QS"),
    ("fire_hood", "0132", "20230928162118", "HS", "QS"),
}


def inventory(root: Path, *, categories=None, normal_only=False):
    if not root.is_dir():
        raise ValueError(f"Invalid Real-IAD root: {root}")
    grouped = defaultdict(lambda: defaultdict(list))
    source_types = defaultdict(set)
    errors = Counter()
    resolutions = Counter()
    for folder, directories, filenames in os.walk(root):
        relative = Path(folder).relative_to(root).parts
        if not relative and categories is not None:
            directories[:] = [name for name in directories if name in categories]
        if normal_only and 'NG' in directories:
            directories.remove('NG')
        names = set(filenames)
        for name in filenames:
            if not name.lower().endswith(".jpg"):
                continue
            match = FILENAME.fullmatch(name)
            if match is None:
                errors["invalid_filename"] += 1
                continue
            item, serial, status, code, view, stamp = match.groups()
            code = code or "OK"
            if normal_only and code != "OK":
                continue
            tree = relative[1:] if relative[:2] == (item, item) else relative
            serial_folder = tree[-1] if tree else ""
            same_serial = (serial_folder.startswith("S") and serial_folder[1:].isdigit()
                           and int(serial_folder[1:]) == int(serial))
            allowed_layout = tree[:-1] == (item, status) if code == "OK" else (
                len(tree) == 4 and tree[:2] == (item, status)
                and (tree[2] == code or (item, serial, stamp, tree[2], code) in RESOLVED_CODES)
            )
            if not same_serial or not allowed_layout or (status == "OK") != (code == "OK"):
                errors["invalid_path"] += 1
                continue
            if code != "OK" and tree[2] != code:
                resolutions["filename_priority_views"] += 1
            if code != "OK" and code not in CODES:
                errors[f"unknown_code:{code}"] += 1
                continue
            path = Path(folder) / name
            mask = path.with_suffix(".png")
            grouped[item, f"{int(serial):04d}", code, stamp][view].append(
                Capture(view, path, mask if mask.name in names else None)
            )
            if code != "OK":
                source_types[item].add(code)
    counts = defaultdict(Counter)
    products = []
    for key, captures in sorted(grouped.items()):
        item, _, code, _ = key
        kind = "normal" if code == "OK" else "defective"
        complete = set(captures) == set(VIEWS) and all(len(v) == 1 for v in captures.values())
        if not complete:
            counts[item][f"{kind}_incomplete"] += 1
            continue
        ordered = tuple(captures[v][0] for v in VIEWS)
        products.append(Product(*key, ordered))
        counts[item][kind] += 1
        if code != "OK":
            counts[item][code] += 1
            counts[item]["ng_views_missing_mask"] += sum(v.gt is None for v in ordered)
            counts[item]["ng_all_views_have_mask"] += all(v.gt is not None for v in ordered)
    if not products:
        raise ValueError(f"No complete C1–C5 sets in {root}; errors={dict(errors)}")
    return products, source_types, {
        "classes": {item: dict(c) for item, c in sorted(counts.items())},
        "errors": dict(errors), "resolutions": dict(resolutions),
    }


def transform(raster: np.ndarray, flip: bool):
    return raster[:, ::-1].copy() if flip else raster.copy()


def load_product(product: Product, flips: dict, *, allow_ng=False):
    images, masks, history = [], [], []
    if product.code != "OK" and not allow_ng:
        raise Rejected("NG source disabled")
    for capture in product.captures:
        flip = flips.get(product.item, {}).get(capture.view, False)
        if type(flip) is not bool:
            raise ValueError(f"Expected Boolean flip for {product.item}/{capture.view}")
        with Image.open(capture.image) as image:
            rgb = np.asarray(image.convert("RGB"))
        gt = np.zeros(rgb.shape[:2], dtype=bool)
        if capture.gt is not None and product.code != "OK":
            with Image.open(capture.gt) as mask:
                gt = np.asarray(mask.convert("L")) > 0
            if gt.shape != rgb.shape[:2]:
                raise Rejected("Original GT does not align with source")
        elif product.code != "OK":
            raise Rejected("NG source has unknown per-view GT")
        images.append(transform(rgb, flip))
        masks.append(transform(gt, flip))
        history.append(flip)
    return images, masks, history
