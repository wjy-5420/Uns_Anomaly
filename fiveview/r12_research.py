"""Adapters and evidence checks for the archived R10–R12 research runs."""
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np
from PIL import Image

from .anomalyany_cpu import validate_edit_input
from .data import inventory
from .roi import file_sha
from .r12_validation import (CONFIG, SCHEMA, VISIBILITY, capture_key, inside,
                             read_mask, require, rgb)


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text())


def index_dataset(dataset, features):
    products, _, diagnostics = inventory(dataset)
    normals = {f'{p.item}/OK/OK/S{p.serial}/{p.timestamp}':
               {v.view: str(v.image.relative_to(dataset)) for v in p.captures}
               for p in products if p.code == 'OK'}
    scanned = {str(p.relative_to(dataset)) for p in dataset.rglob('*.png')}
    observed = rows(features)
    masks = {r['source'] for r in observed}
    unindexed = scanned - masks
    empty_unindexed = 0
    unreadable_unindexed = []
    for path in sorted(unindexed):
        try:
            read_mask(inside(dataset, path), source=True)
        except ValueError as exc:
            if str(exc) == 'EMPTY_SOURCE_MASK':
                empty_unindexed += 1
            else:
                unreadable_unindexed.append(path)
        except OSError:
            unreadable_unindexed.append(path)
    groups = defaultdict(set)
    for r in observed:
        groups[r['category'], r['product'], r['defect_type'], r['capture']].add(r['view'])
    categories = sorted({p.item for p in products} | {r['category'] for r in observed})
    summary = {'categories': categories, 'png_files': len(scanned), 'feature_rows': len(observed),
               'feature_paths_missing': sorted(masks - scanned),
               'png_without_feature_rows': sorted(unindexed), 'empty_unindexed_png': empty_unindexed,
               'unreadable_or_invalid_unindexed_png': unreadable_unindexed,
               'duplicate_feature_paths': len(observed) - len(masks),
               'single_positive_capture_groups': sum(len(v) == 1 for v in groups.values()),
               'complete_captures': len(products), 'complete_normal_captures': len(normals),
               'inventory_diagnostics': diagnostics}
    return summary, normals, observed


def evidence_classifier(path):
    evidence = read_json(path)
    hotspots = defaultdict(list)
    for row in evidence['hotspots']:
        hotspots[row['category'], row['view']].append(
            (float(row['x']), float(row['y']), float(row['radius'])))
    singles = {tuple(row) for row in evidence['single']}

    def classify(row):
        category, code, view, serial, stamp = (row[k] for k in
                    ('category', 'defect_type', 'view', 'product', 'capture'))
        x, y = float(row['center_x']), float(row['center_y'])
        if any(math.hypot(x - cx, y - cy) <= radius
               for cx, cy, radius in hotspots[category, view]):
            return 'A'
        return 'B' if (category, code, view, str(int(serial)), stamp) in singles else 'C'

    return evidence, classify


def import_row(row, mask_root, r11, evidence, *, origin):
    paths = json.loads(row['normal_images'])
    view = row['view']
    guide = inside(mask_root, row['mask'])
    level = (row.get('evidence_level') or 'A').split('_', 1)[0]
    require(level in {'A', 'B', 'C'} and level == evidence, 'LOCATION_EVIDENCE_MISMATCH')
    job = {
        'schema_version': SCHEMA, 'job_id': row['candidate_id'], 'category': row['category'],
        'defect_type': row['defect_type'], 'target_view': view,
        'normal_capture_id': capture_key(paths[view])[0], 'normal_images': paths,
        'normal_image_hashes': json.loads(row['normal_hashes']),
        'source_ng_mask': row['source'], 'source_ng_mask_sha256': row['sha256'],
        'guidance_mask': str(guide), 'guidance_mask_sha256': row['placed_mask_sha256'],
        'mask_area': int(row['area']), 'crop': json.loads(row['crop']),
        'augmentation': {'variant': row['variant'], 'angle': float(row['angle']),
                         'scale': float(row['scale']), 'dx': int(row['dx']), 'dy': int(row['dy'])},
        'evidence_level': level, 'location_id': row['location_id'],
        'visibility_status': VISIBILITY, 'generation_config': CONFIG,
        'seed': int(row.get('seed') or 42), 'origin': origin,
    }
    if row['parent_id'] != row['candidate_id']:
        parent = r11[row['parent_id']]
        require(row['source'] == parent['source'] and row['view'] == parent['view']
                and row['location_id'] == parent['location_id'], 'PARENT_PROVENANCE_MISMATCH')
        job['placement_base'] = parent['path']
        job['placement_base_sha256'] = parent['hash']
        job['placement_anchor'] = [round(float(parent[axis])) for axis in ('x', 'y')]
    return job


def r11_placements(directory):
    data = rows(directory / 'manifest.csv')
    parents = {}
    missing = []
    for row in data:
        if row['status'] != 'REVIEW_REQUIRED':
            continue
        path = inside(directory, row['mask'])
        if path.is_file():
            parents[row['candidate_id']] = {**row, 'path': str(path), 'hash': file_sha(path)}
        else:
            missing.append(row['candidate_id'])
    return data, parents, missing


def diffusion_audit(dataset, directory, parents):
    historic = read_json(directory / 'summary.json')
    checked = []
    for row in historic:
        if row['status'] != 'COMPLETED':
            jid = row['candidate_id']
            try:
                parent = parents[jid]
                view = parent['view']
                x0, y0, x1, y1 = json.loads(parent['crop'])
                original = rgb(inside(dataset, json.loads(parent['normal_images'])[view]))
                guide = read_mask(Path(parent['path']))
                validate_edit_input(original[y0:y1, x0:x1], guide[y0:y1, x0:x1],
                                    CONFIG['size'], CONFIG['steps'], CONFIG['edit_fraction'])
                reason = 'HISTORIC_FAILURE_NOT_REPRODUCED'
            except (OSError, KeyError, ValueError) as exc:
                reason = str(exc)
            checked.append({'id': jid, 'status': row['status'], 'reason': row['error'],
                            'current_preflight': reason})
            continue
        cfg = row['config']
        jid, view = cfg['candidate_id'], cfg['view']
        target = directory / jid
        try:
            sources = json.loads(cfg['source_images'])
            original = rgb(inside(dataset, sources[view]))
            for v, path in sources.items():
                digest = file_sha(inside(dataset, path))
                require(digest == cfg['source_image_hashes'][v], f'SOURCE_IMAGE_CHANGED:{v}')
                if v != view:
                    require(digest == file_sha(target / f'{v}.jpg'), f'PRESERVED_VIEW_CHANGED:{v}')
            require(file_sha(inside(dataset, cfg['source_mask'])) == cfg['source_mask_sha256'],
                    'SOURCE_MASK_CHANGED')
            require(file_sha(parents[jid]['path']) == cfg['placed_mask_sha256'],
                    'PLACED_MASK_CHANGED')
            guide = read_mask(target / 'guidance-mask.png')
            require(np.array_equal(guide, read_mask(parents[jid]['path'])), 'GUIDANCE_CHANGED')
            with Image.open(target / 'original.png') as image:
                require(np.array_equal(original, np.asarray(image)), 'ORIGINAL_COPY_CHANGED')
            with Image.open(target / f'{view}.png') as image:
                edited = np.asarray(image)
            diff = np.abs(edited.astype(np.int16) - original.astype(np.int16)).max(axis=2)
            require(not diff[~guide].any(), 'OUTSIDE_CHANGE')
            changed = read_mask(target / 'changed-mask.png')
            require(np.array_equal(changed, diff >= 2), 'CHANGED_MASK_MISMATCH')
            checked.append({'id': jid, 'status': 'REVERIFIED', 'outside_changed': 0,
                            'untouched_views': 4, 'inference_seconds': row['inference_seconds']})
        except (ValueError, OSError, KeyError) as exc:
            checked.append({'id': jid, 'status': 'RECHECK_FAILED', 'reason': str(exc)})
    seconds = [r['inference_seconds'] for r in checked if r['status'] == 'REVERIFIED']
    return {'summary_rows': len(historic), 'status_counts': dict(Counter(r['status'] for r in checked)),
            'median_inference_seconds': statistics.median(seconds) if seconds else None,
            'cases': checked}
