"""Read-only R12 input and deterministic class-balanced planning."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from ..anomalyany_cpu import validate_edit_input
from ..r12 import read_jobs, stable_key
from ..r12_validation import (CONFIG, READY, SCHEMA, VISIBILITY, capture_key, inside,
                              mask_digest, read_mask, require, rgb)
from ..roi import file_sha
from ..types import CODES, VIEWS


def load_manifest(path):
    jobs = read_jobs(path)
    seen = set()
    for job in jobs:
        validate_record(job)
        jid = job['job_id']
        require(jid not in seen, f'Duplicate job ID: {jid}')
        seen.add(jid)
    require(bool(jobs), 'Empty manifest')
    return jobs


def validate_record(job):
    require(isinstance(job, dict), 'Expected JSON object')
    require(job.get('schema_version') == SCHEMA and job.get('generation_config') == CONFIG
            and job.get('validation_status') == READY and job.get('visibility_status') == VISIBILITY,
            'Unsupported R12 job contract')
    require(isinstance(job.get('job_id'), str) and re.fullmatch('[0-9a-f]{24}', job['job_id']) is not None,
            'Invalid job ID')
    require(job.get('defect_type') in CODES and job.get('target_view') in VIEWS
            and isinstance(job.get('category'), str) and re.fullmatch('[a-z0-9_]+', job['category']) is not None,
            'Invalid category, defect or view')
    require(job.get('evidence_level') in ('A', 'B', 'C') and type(job.get('seed')) is int
            and 0 <= job['seed'] < 2**63 and job.get('split_status') in {
                'UNFILTERED_EXPLORATORY', 'TRAIN_SOURCES_CONFIRMED', 'SPLIT_LEAK_BLOCKED',
                'NON_TRAIN_OR_UNKNOWN'}, 'Invalid evidence, split or seed')
    for key in ('normal_images', 'normal_image_hashes'):
        require(isinstance(job.get(key), dict) and set(job[key]) == set(VIEWS), f'Invalid {key}')
    for digest in (*job['normal_image_hashes'].values(), job.get('guidance_mask_sha256', ''),
                   job.get('source_ng_mask_sha256', ''), job.get('guidance_pixel_sha256', '')):
        require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), 'Invalid SHA-256')
    require(type(job.get('mask_area')) is int and job['mask_area'] > 0, 'Invalid mask area field')
    require(isinstance(job.get('crop'), list) and len(job['crop']) == 4
            and all(type(n) is int for n in job['crop']), 'Invalid crop field')
    require(all(isinstance(job.get(key), str) and job[key] for key in
                ('guidance_mask', 'normal_capture_id', 'source_ng_mask')), 'Missing path or capture')
    require(all(isinstance(p, str) and p for p in job['normal_images'].values()), 'Invalid image path')


@dataclass(frozen=True)
class Prepared:
    images: dict
    original: np.ndarray
    mask: np.ndarray


def check_sources(job, paths):
    for view, path in paths.items():
        require(file_sha(path) == job['normal_image_hashes'][view], f'Normal SHA-256 mismatch: {view}')


def prepare(job, dataset, manifest_parent):
    validate_record(job)
    category, code, view = (job[k] for k in ('category', 'defect_type', 'target_view'))
    capture = job['normal_capture_id']
    paths = {}
    for v, rel in job['normal_images'].items():
        require(capture_key(rel) == (capture, v)
                and capture.split('/')[:3] == [category, 'OK', 'OK'], 'Normal capture mismatch')
        paths[v] = inside(dataset, rel)
    check_sources(job, paths)
    source, source_view = capture_key(job['source_ng_mask'])
    require(source.split('/')[:3] == [category, 'NG', code] and source_view == view,
            'NG source identity mismatch')
    require(file_sha(inside(dataset, job['source_ng_mask'])) == job['source_ng_mask_sha256'],
            'Source NG mask SHA-256 mismatch')
    path = Path(job['guidance_mask'])
    path = path if path.is_absolute() else inside(manifest_parent, str(path))
    require(file_sha(path) == job['guidance_mask_sha256'], 'Guidance SHA-256 mismatch')
    mask = read_mask(path)
    original = rgb(paths[view])
    require(original.shape == (1024, 1024, 3) and mask.shape == original.shape[:2], 'Image shape mismatch')
    require(mask.sum() == job['mask_area'] and mask_digest(mask) == job['guidance_pixel_sha256'],
            'Guidance content mismatch')
    x0, y0, x1, y1 = job['crop']
    require(0 <= x0 < x1 <= 1024 and 0 <= y0 < y1 <= 1024
            and x1 - x0 == y1 - y0 == CONFIG['crop_size'], 'Crop out of range')
    cropped = mask[y0:y1, x0:x1]
    require(cropped.sum() == mask.sum(), 'Crop clips mask')
    validate_edit_input(original[y0:y1, x0:x1], cropped, CONFIG['size'], CONFIG['steps'],
                        CONFIG['edit_fraction'])
    return Prepared(paths, original, mask)


def ordered_jobs(jobs, selection_seed):
    """Build per-class rankings, then interleave classes."""
    groups = defaultdict(list)
    for job in jobs:
        groups[job['category']].append(job)
    order = {}
    overall_evidence = Counter()
    overall_type = Counter()
    for category, group in sorted(groups.items()):
        counters = {key: Counter() for key in (
            'normal_capture_id', 'source_ng_mask_sha256', 'target_view', 'defect_type', 'evidence_level')}
        pool = sorted(group, key=lambda j: stable_key(selection_seed, j['job_id']))
        order[category] = []
        while pool:
            job = min(pool, key=lambda j: (
                counters['normal_capture_id'][j['normal_capture_id']],
                counters['source_ng_mask_sha256'][j['source_ng_mask_sha256']],
                counters['defect_type'][j['defect_type']],
                counters['target_view'][j['target_view']],
                counters['evidence_level'][j['evidence_level']],
                overall_type[j['defect_type']], overall_evidence[j['evidence_level']]))
            pool.remove(job)
            order[category].append(job)
            for key, count in counters.items():
                count[job[key]] += 1
            if len(order[category]) <= 5:
                overall_type[job['defect_type']] += 1
                overall_evidence[job['evidence_level']] += 1
    return order


def select(jobs, seed, per_class=None):
    order = ordered_jobs(jobs, seed)
    n = max(map(len, order.values()), default=0) if per_class is None else per_class
    return [group[i] for i in range(n) for group in order.values() if len(group) > i]
