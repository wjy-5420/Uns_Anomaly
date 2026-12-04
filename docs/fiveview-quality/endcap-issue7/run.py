"""Reproduce the end_cap pairwise depth, graph cycle and landmark audit."""
import csv
import hashlib
from itertools import combinations, permutations
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch

from fiveview.geometry import backproject, project, reproject, valid_depth
from fiveview.models import MASt3RMatching, VGGTGeometry
from fiveview.types import Defect, Rejected

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get('ENDCAP_AUDIT_OUTPUT', 'outputs/issue7-endcap-repro'))
ROOT = Path(os.environ.get('REALIAD_DATA_ROOT', Path.home() / 'MV/dataset')) / 'raw/end_cap'
REF = json.loads((HERE / 'references.json').read_text())
THRESHOLD = 8.0
VIEWS = tuple(range(5))


def inputs(sample, annotations):
    paths = sorted((ROOT / 'OK' / sample).glob('*.jpg'))
    expected = {Path(row['path']).name: row['sha256']
                for row in json.loads((HERE / 'source-manifest.json').read_text())}
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected.get(path.name):
            raise ValueError(f'Image does not match the frozen reference: {path}')
    images = [np.asarray(Image.open(path).convert('RGB')) for path in paths]
    assert len(images) == len(annotations) == 5
    points = [np.array([np.mean(np.asarray(box).reshape(2, 2), axis=0), glyph])
              for box, glyph in annotations]
    return images, points


def transfer(edge, xy):
    source, target = edge
    height, width = target.depth.shape
    x, y = np.rint(xy).astype(int)
    d, c = source.depth[y, x], source.confidence[y, x]
    if not valid_depth(d, c, 1.1):
        return None, 'undetermined'
    uv, zs = reproject(target, backproject(source, xy[None], np.array([d])))
    uv, z = uv[0], zs[0]
    if not np.isfinite(uv).all() or not np.isfinite(z) or z <= 0:
        return None, 'undetermined'
    x, y = np.rint(uv).astype(int)
    if not (0 <= x < width and 0 <= y < height):
        return uv, 'out_of_frame'
    observed = target.depth[y, x]
    if not valid_depth(observed, target.confidence[y, x], 1.1):
        return uv, 'undetermined'
    if z > observed * 1.05:
        return uv, 'predicted_occlusion'
    if z < observed * .95:
        return uv, 'undetermined'
    return uv, 'supported'


def score(uv, status, expected):
    error = None if uv is None else float(np.linalg.norm(uv - expected))
    if status == 'supported':
        status = 'correct' if error <= THRESHOLD else 'mismatch'
    return error, status


def shape_iou(edge, source_box, target_box):
    def ellipse(box):
        corners = np.asarray(box).reshape(2, 2)
        center = corners.mean(axis=0)
        axes = (corners[1] - corners[0]) / 2
        angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        return center + np.c_[np.cos(angles), np.sin(angles)] * axes

    projected = [transfer(edge, pt) for pt in ellipse(source_box)]
    if any(state != 'supported' for _, state in projected):
        return None
    masks = []
    for contour in ([uv for uv, _ in projected], ellipse(target_box)):
        mask = np.zeros(edge[1].depth.shape, dtype=np.uint8)
        cv2.fillPoly(mask, [np.rint(contour).astype(np.int32)], 1)
        masks.append(mask.astype(bool))
    a, b = masks
    return float((a & b).sum() / (a | b).sum())


def audit_depth(model, images, points, annotations):
    edges = {}
    rows = []
    for a, b in combinations(VIEWS, 2):
        ca, cb = model.infer([images[a], images[b]])
        for i, j, edge in ((a, b, (ca, cb)), (b, a, (cb, ca))):
            edges[i, j] = edge
            iou = shape_iou(edge, annotations[i][0], annotations[j][0])
            for name, origin, expected in zip(REF['landmarks'], points[i], points[j], strict=True):
                uv, status = transfer(edge, origin)
                error, state = score(uv, status, expected)
                rows.append(('pairwise', f'C{i+1}-C{j+1}', name, state, error, iou if name == 'terminal_zero' else None))
        print(f'depth C{a+1}-C{b+1}', flush=True)
    # Traverse each ordered three-view cycle. Score every intermediate hop
    # against its independent reference so a small loop error cannot hide drift.
    for a, b, c in permutations(VIEWS, 3):
        route = f'C{a+1}-C{b+1}-C{c+1}-C{a+1}'
        for n, name in enumerate(REF['landmarks']):
            coord = points[a][n]
            for hop, (i, j) in enumerate(((a, b), (b, c), (c, a)), 1):
                coord, status = transfer(edges[i, j], coord)
                error, state = score(coord, status, points[j][n])
                rows.append(('cycle', f'{route}/{hop}', name, state, error, None))
                if status != 'supported':
                    break
    return rows


def audit_matches(model, images, points):
    rows = []
    for a, b in combinations(VIEWS, 2):
        matches = model.match(images[a], images[b])
        for i, j, source, target in ((a, b, matches.first_xy, matches.second_xy),
                                     (b, a, matches.second_xy, matches.first_xy)):
            for name, origin, expected in zip(REF['landmarks'], points[i], points[j], strict=True):
                distances = np.linalg.norm(source - origin, axis=1)
                nearest = int(distances.argmin()) if len(distances) else None
                found = nearest is not None and distances[nearest] <= THRESHOLD
                uv = target[nearest] if found else None
                error, state = score(uv, 'supported' if found else 'undetermined', expected)
                rows.append(('automatic_match', f'C{i+1}-C{j+1}', name, state, error, None))
        print(f'matches C{a+1}-C{b+1}', flush=True)
    return rows


def audit_ps_masks(model):
    """Compare projected PS masks with observed target outlines, without fitting."""
    with (HERE / 'ps-mask-reference.csv').open(newline='') as handle:
        references = list(csv.DictReader(handle))
    with (OUT / 'ps-mask-projection.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('sample', 'route', 'status', 'source_area_px', 'target_area_px',
                         'projected_area_px', 'iou', 'centroid_error_px', 'reason'))
        for sample in ('S0001', 'S0003', 'S0004'):
            observations = sorted((row for row in references if row['sample'] == sample),
                                  key=lambda row: row['view'])
            if [row['view'] for row in observations] != [f'C{v+1}' for v in VIEWS]:
                raise ValueError(f'Incomplete PS mask reference: {sample}')
            images, masks = [], []
            for row in observations:
                path = ROOT / 'NG/PS' / sample / row['mask']
                if hashlib.sha256(path.read_bytes()).hexdigest() != row['mask_sha256']:
                    raise ValueError(f'Mask does not match the frozen reference: {path}')
                image = np.asarray(Image.open(path.with_suffix('.jpg')).convert('RGB'))
                mask = np.asarray(Image.open(path).convert('L')) != 0
                if mask.shape != image.shape[:2] or mask.sum() != int(row['area_px']):
                    raise ValueError(f'Invalid reference mask: {path}')
                images.append(image)
                masks.append(mask)
            for a, b in combinations(VIEWS, 2):
                ca, cb = model.infer([images[a], images[b]])
                for i, j, cameras in ((a, b, (ca, cb)), (b, a, (cb, ca))):
                    source, target = masks[i], masks[j]
                    prefix = sample, f'C{i+1}-C{j+1}'
                    try:
                        prediction = project(Defect(0, source, 'PS', {}), cameras)[1]
                    except Rejected as error:
                        writer.writerow((*prefix, 'undetermined', source.sum(), target.sum(),
                                         '', '', '', str(error)))
                        continue
                    footprint = prediction.mask
                    iou = (footprint & target).sum() / (footprint | target).sum()
                    error = None
                    if footprint.any():
                        center = np.argwhere(footprint).mean(axis=0)
                        error = np.linalg.norm(center - np.argwhere(target).mean(axis=0))
                    writer.writerow((*prefix, prediction.visibility, source.sum(), target.sum(),
                                     footprint.sum(), iou, error, ''))
                handle.flush()
                print(f'{sample} PS C{a+1}-C{b+1}', flush=True)


def main():
    mode = sys.argv[1]
    torch.set_num_threads(4)
    if mode in ('depth', 'ps'):
        model = VGGTGeometry(Path('third_party/vggt'), Path('weights/vggt-model.pt'), 224)
    elif mode == 'matches':
        model = MASt3RMatching(Path('third_party/mast3r'), Path('weights/mast3r-metric.pth'), 512)
    else:
        raise ValueError(mode)
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == 'ps':
        audit_ps_masks(model)
        return
    for sample, annotations in REF['samples'].items():
        print(sample, flush=True)
        images, points = inputs(sample, annotations)
        rows = (audit_depth(model, images, points, annotations) if mode == 'depth'
                else audit_matches(model, images, points))
        with (OUT / f'{mode}-{sample}.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(('method', 'route', 'landmark', 'status', 'error_px', 'ellipse_iou'))
            writer.writerows(rows)


if __name__ == '__main__':
    main()
