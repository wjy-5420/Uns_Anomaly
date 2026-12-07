"""Local durable output publication, recovery, and lossless pixel checks."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from math import isclose
import os
import shutil
from time import perf_counter
from uuid import uuid4

import fcntl
import numpy as np
from PIL import Image

from .jobs import check_sources
from ..r12 import encode
from ..r12_validation import read_mask, require
from ..roi import file_sha
from ..types import VIEWS

SCHEMA = 'r13.result.v1'


def now():
    return datetime.now(timezone.utc).isoformat()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable_json(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as stream:
        stream.write(encode(value) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
    sync_dir(path.parent)


def read_json(path):
    return json.loads(path.read_text())


@contextmanager
def machine_lock(path):
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another process owns {path}') from exc
        yield


def pixels(original, edited, mask, threshold):
    require(edited.shape == original.shape and edited.dtype == original.dtype == np.uint8,
            'Output RGB shape or dtype mismatch')
    difference = edited.astype(np.int16) - original.astype(np.int16)
    absolute = np.abs(difference)
    maximum = absolute.max(axis=2)
    outside = int(np.count_nonzero(maximum[~mask]))
    require(outside == 0, f'Outside mask changed: {outside}')
    changed = maximum >= threshold
    count = int(changed.sum())
    require(count > 0, f'No mask pixels reached threshold {threshold}')
    luminance = difference[mask] @ np.array([.2126, .7152, .0722])
    return changed, {
        'mask_area': int(mask.sum()), 'inside_changed': count, 'outside_changed': outside,
        'inside_change_ratio': float(count / mask.sum()),
        'inside_mean_absolute_rgb_difference': float(absolute[mask].mean()),
        'inside_maximum_change': int(maximum[mask].max()),
        'inside_mean_luminance_change': float(luminance.mean()),
        'change_threshold': threshold,
    }


def raster(path):
    with Image.open(path) as im:
        require(im.format == 'PNG' and im.mode == 'RGB', 'Result must be lossless RGB PNG')
        return np.asarray(im)


def save_image(path, raster):
    Image.fromarray(raster).save(path, compress_level=1)


def sha_fields(folder):
    return {p.name: file_sha(p) for p in sorted(folder.iterdir()) if p.name != 'result.json'}


def audit_folder(folder, job, prepared, identity, result=None, *, transport=False):
    result = read_json(folder / 'result.json') if result is None else result
    gid = identity['generation_id']
    require(result['schema_version'] == SCHEMA and result['identity'] == identity
            and result['generation_id'] == gid and result['job_id'] == job['job_id']
            and result['input'] == job, 'Result identity differs from plan')
    require(result['integrity_status'] == 'INTEGRITY_PASSED'
            and result['quality_status'] in ('QUALITY_REVIEW_REQUIRED', 'QUALITY_ACCEPTED', 'QUALITY_REJECTED')
            and result['training_approval'] == 'BLOCKED', 'Invalid result status')
    files = {'generated.png', 'guidance_mask.png', 'changed_mask.png', 'comparison.png'}
    if identity['storage'] == 'copy':
        files.update(f'{v}.jpg' for v in VIEWS if v != job['target_view'])
    hashes = dict(result['files'])
    if transport:
        hashes.pop('comparison.png', None)
    require(set(result['files']) == files and sha_fields(folder) == hashes
            and result['output_image_sha256'] == result['files']['generated.png'], 'Result file SHA-256 mismatch')
    edited = raster(folder / 'generated.png')
    changed, metrics = pixels(prepared.original, edited, prepared.mask, identity['threshold'])
    recorded = result['metrics']
    require(recorded.keys() == metrics.keys() and all(
                isclose(value, recorded[key], abs_tol=1e-12) if isinstance(value, float)
                else value == recorded[key] for key, value in metrics.items())
            and np.array_equal(read_mask(folder / 'guidance_mask.png'), prepared.mask)
            and np.array_equal(read_mask(folder / 'changed_mask.png'), changed),
            'Result metrics or masks differ from encoded PNG')
    check_sources(job, prepared.images)
    expected = {v: ('generated.png' if v == job['target_view'] else
                    f'{v}.jpg' if identity['storage'] == 'copy' else job['normal_images'][v])
                for v in VIEWS}
    require(result['five_view_images'] == expected, 'Five-view composition mismatch')
    if identity['storage'] == 'copy':
        require(all(file_sha(folder / f'{v}.jpg') == job['normal_image_hashes'][v]
                    for v in VIEWS if v != job['target_view']), 'Copied normal view changed')
    return result


class Store:
    def __init__(self, output):
        self.output = output
        self.final = output / 'jobs'
        self.staging = output / 'staging'
        self.states = output / 'state'
        self.quarantine = output / 'quarantine'
        for folder in (self.final, self.staging, self.states, self.quarantine):
            folder.mkdir(parents=True, exist_ok=True)

    def state(self, gid):
        path = self.states / f'{gid}.json'
        return read_json(path) if path.is_file() else {'status': 'PENDING', 'attempts': 0}

    def update(self, gid, status, attempts, **detail):
        durable_json(self.states / f'{gid}.json', {
            'generation_id': gid, 'status': status, 'attempts': attempts, 'time': now(), **detail})

    def isolate(self, folder):
        if folder.exists():
            folder.replace(self.quarantine / f'{folder.name}-{uuid4().hex[:12]}')
            sync_dir(folder.parent)
            sync_dir(self.quarantine)

    def publish(self, stage, gid):
        sync_dir(stage)
        stage.rename(self.final / gid)
        sync_dir(self.final)
        sync_dir(self.staging)


def comparison(job, prepared, edited, changed):
    from PIL import ImageDraw
    x0, y0, x1, y1 = job['crop']
    crop = np.s_[y0:y1, x0:x1]
    canvas = Image.new('RGB', (1024, 296), '#eeeeee')
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), f"{job['category']} {job['defect_type']} {job['target_view']} | {job['job_id']}",
              fill='black')
    views = [('Normal', prepared.original[crop]), ('Guidance', prepared.mask[crop].astype('uint8') * 255),
             ('Generated', edited[crop]), ('Changed', changed[crop].astype('uint8') * 255)]
    for i, (title, array) in enumerate(views):
        draw.text((256 * i + 8, 23), title, fill='black')
        canvas.paste(Image.fromarray(array), (256 * i, 40))
    return canvas


def write_stage(store, identity, job, prepared, edited, details, event):
    gid = identity['generation_id']
    stage = store.staging / gid
    stage.mkdir()
    start = perf_counter()
    changed, metrics = pixels(prepared.original, edited, prepared.mask, identity['threshold'])
    details['timings']['validation'] = perf_counter() - start
    start = perf_counter()
    save_image(stage / 'generated.png', edited)
    event('SAVING')
    save_image(stage / 'guidance_mask.png', prepared.mask.astype('uint8') * 255)
    save_image(stage / 'changed_mask.png', changed.astype('uint8') * 255)
    comparison(job, prepared, edited, changed).save(stage / 'comparison.png', compress_level=1)
    view = job['target_view']
    view_mapping = {}
    for v, path in prepared.images.items():
        if v == view:
            view_mapping[v] = 'generated.png'
        elif identity['storage'] == 'copy':
            view_mapping[v] = f'{v}.jpg'
            shutil.copyfile(path, stage / view_mapping[v])
        else:
            view_mapping[v] = job['normal_images'][v]
    files = sha_fields(stage)
    for path in stage.iterdir():
        with path.open('rb') as stream:
            os.fsync(stream.fileno())
    details['timings']['storage'] = perf_counter() - start
    result = {'schema_version': SCHEMA, 'job_id': job['job_id'], 'generation_id': gid,
              'identity': identity, 'input': job, 'five_view_images': view_mapping,
              'files': files, 'output_image_sha256': files['generated.png'], 'metrics': metrics,
              'integrity_status': 'INTEGRITY_PASSED', 'quality_status': 'QUALITY_REVIEW_REQUIRED',
              'generation_status': 'GENERATED', 'training_approval': 'BLOCKED', **details}
    started = perf_counter()
    audit_folder(stage, job, prepared, identity, result=result)
    details['timings']['encoded_audit'] = perf_counter() - started
    result['completed_at'] = now()
    return stage, result
