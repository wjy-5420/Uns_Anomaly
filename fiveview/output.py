"""Write flat class directories and the existing release's D1 detection IDs."""
from collections import defaultdict
import json
import os
from tempfile import NamedTemporaryFile

from PIL import Image

from .data import transform
from .quality import annotations
from .types import CODES

D1_IDS = {code: index for index, code in enumerate(CODES)}


def write_json(path, value):
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temp_path = stream.name
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and os.path.exists(temp_path):
            os.unlink(temp_path)



def png(path, pixels):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


def save_product(root, source_root, product, job, results, history):
    base = root / job["split"] / product.item
    rows = []
    for index, (capture, result) in enumerate(zip(product.captures, results, strict=True)):
        generated, new, old, visibility, metrics = result
        flip = history[index]
        generated, new, old = (transform(raster, flip) for raster in (generated, new, old))
        full = new | old
        stem = (f"S{product.serial}-{product.code}-{product.timestamp}"
                f"_{job['generation_id']}_{job['defect_code']}_{capture.view}")
        image = base / "images" / f"{stem}.png"
        mask = base / "masks" / f"{stem}.png"
        label = base / "labels" / f"{stem}.json"
        png(image, generated)
        png(mask, new.astype("uint8") * 255)
        original_boxes = annotations(old, D1_IDS[product.code]) if product.code != "OK" else []
        new_boxes = annotations(new, D1_IDS[job["defect_code"]])
        total_mask = mask
        if product.code != "OK":
            total_mask = base / "masks_all" / f"{stem}.png"
            png(total_mask, full.astype("uint8") * 255)
        row = {
            "view": capture.view,
            "source_image": capture.image.relative_to(source_root).as_posix(),
            "source_gt": capture.gt.relative_to(source_root).as_posix() if capture.gt else None,
            "image": image.relative_to(root).as_posix(),
            "new_mask": mask.relative_to(root).as_posix(),
            "all_mask": total_mask.relative_to(root).as_posix(),
            "label_file": label.relative_to(root).as_posix(),
            "image_label": int(full.any()),
            "new_image_label": int(new.any()),
            "width": int(generated.shape[1]),
            "height": int(generated.shape[0]),
            "visibility": visibility,
            "horizontal_flip_working": flip,
            "annotations": original_boxes + new_boxes,
            "new_annotations": new_boxes,
            "source_annotations": original_boxes,
            "quality": metrics,
        }
        label.parent.mkdir(parents=True, exist_ok=True)
        write_json(label, {**row, "product_label": 1, "generated_id": job["generation_id"]})
        rows.append(row)
    return rows


def write_coco(root, records):
    data = defaultdict(lambda: {"images": [], "annotations": [],
                                "categories": [{"id": n + 1, "name": c} for c, n in D1_IDS.items()]})
    for record in records:
        dataset = data[record["split"]]
        for view in record["views"]:
            index = len(dataset["images"]) + 1
            dataset["images"].append({"id": index, "file_name": view["image"],
                                      "height": view["height"], "width": view["width"]})
            for annotation in view["annotations"]:
                x, y, x2, y2 = annotation["bbox"]
                width, height = x2 - x, y2 - y
                dataset["annotations"].append({
                    "id": len(dataset["annotations"]) + 1, "image_id": index,
                    "category_id": annotation["class_id"] + 1, "bbox": [x, y, width, height],
                    "area": width * height, "iscrowd": 0,
                })
    for split, dataset in data.items():
        write_json(root / f"coco_{split}.json", dataset)
