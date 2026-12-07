"""Portable R12 inputs and independent, restartable candidate expansion."""
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import json
import shutil
import tempfile
from typing import NamedTuple

import cv2

from ..data import inventory
from ..r12 import fill_category, job_pair, parse, read_jobs, save_mask, write_jobs, write_json
from ..r12_research import evidence_classifier, rows
from ..r12_validation import CONFIG, SplitIndex, Validator, capture_key, inside, require
from ..r13.jobs import validate_record
from ..r13.store import durable_json, read_json
from ..roi import file_sha

ROOT = Path(__file__).resolve().parents[2]
PARTITION = read_json(Path(__file__).with_name('partition.json'))
TARGET = 200
FIRST15 = [
    'audiojack', 'bottle_cap', 'button_battery', 'end_cap', 'eraser', 'fire_hood', 'mint',
    'mounts', 'pcb', 'phone_battery', 'plastic_nut', 'plastic_plug', 'porcelain_doll',
    'regulator', 'rolled_strip_base',
]
CAMPAIGN_WORKER = 'worker1-production'
ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError)
FEATURES = 'mask_features.csv'
EVIDENCE = 'r12_fill_evidence.json'

require(set(PARTITION) == {'1', '2', '3'} and all(len(v) == 10 for v in PARTITION.values())
        and len({item for group in PARTITION.values() for item in group}) == 30,
        'Invalid worker partition')


def separate_output(output, *inputs):
    output = output.resolve()
    protected = ('r14-local', 'r15-migration-20261204-185106', 'r12-final')
    require(not set(output.parts).intersection(protected), f'Protected output: {output}')
    for path in inputs:
        if path is not None:
            path = path.resolve()
            require(path != output and path not in output.parents and output not in path.parents,
                    f'Output overlaps input: {path}')


@contextmanager
def publish_directory(output):
    require(not output.exists(), f'Output already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{output.name}-', dir=output.parent))
    try:
        yield stage
        require(not output.exists(), f'Output already exists: {output}')
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def copy_checked(source, destination, digest):
    destination.parent.mkdir(parents=True, exist_ok=True)
    require(file_sha(source) == digest, f'Input SHA-256 mismatch: {source}')
    if not destination.exists():
        tmp = destination.with_suffix('.part')
        shutil.copyfile(source, tmp)
        require(file_sha(tmp) == digest, f'Copy SHA-256 mismatch: {source}')
        tmp.replace(destination)
    require(file_sha(destination) == digest, f'Stored SHA-256 mismatch: {destination}')


def portable_masks(job, source_root, output, *, archival=False):
    job = dict(job)
    for field in ('guidance_mask', 'placement_base'):
        if not job.get(field):
            continue
        digest = job[field + '_sha256']
        source = Path(job[field])
        if archival and source.is_absolute():
            if field == 'guidance_mask' and (source_root / 'masks' / source.name).is_file():
                source = source_root / 'masks' / source.name
        else:
            source = inside(source_root, job[field])
        relative = f'masks/{digest}.png'
        copy_checked(source, output / relative, digest)
        job[field] = relative
    return job


def normal_inventory(dataset, categories):
    products, _, diagnostics = inventory(dataset, categories=categories, normal_only=True)
    normals = {f'{p.item}/OK/OK/S{p.serial}/{p.timestamp}':
               {v.view: v.image.relative_to(dataset).as_posix() for v in p.captures}
               for p in products if p.code == 'OK' and p.item in categories}
    return normals, diagnostics


def product_key(job):
    item, _, _, serial, _ = job['normal_capture_id'].split('/')
    return item, serial


def source_image(job):
    return str(Path(job['source_ng_mask']).with_suffix('.jpg'))


def validated(job, root, validator):
    resolved = dict(job)
    for field in ('guidance_mask', 'placement_base'):
        if resolved.get(field):
            resolved[field] = str(inside(root, resolved[field]))
    checked = validator.validate(resolved)
    for field in ('guidance_mask', 'placement_base'):
        if field in job:
            checked[field] = job[field]
    require(validator.split.sha256 is None or checked['split_status'] == 'TRAIN_SOURCES_CONFIRMED',
            checked['split_status'])
    validate_record(checked)
    digest = validator.sha(inside(validator.dataset, source_image(checked)))
    require(job.get('source_ng_image_sha256', digest) == digest, 'NG image SHA-256 mismatch')
    checked['source_ng_image_sha256'] = digest
    return checked


def build_inputs(dataset, manifest, research, output, *, categories=None):
    separate_output(output, dataset, manifest.parent, research)
    scope = set(categories) if categories else {item for group in PARTITION.values() for item in group}
    normals, _ = normal_inventory(dataset, scope)
    cv2.setNumThreads(2)
    validator = Validator(dataset, normals)
    features = research / 'results/r10h_mask_analysis_v2' / FEATURES
    evidence = research / 'inputs' / EVIDENCE
    accepted, rejected = [], []
    ids, pairs = set(), set()
    with publish_directory(output) as stage:
        for entry in read_jobs(manifest):
            if entry['category'] not in scope:
                continue
            try:
                validate_record(entry)
                require(entry['job_id'] not in ids and job_pair(entry) not in pairs,
                        'Duplicate candidate identity')
                job = portable_masks(entry, manifest.parent, stage, archival=True)
                job = validated(job, stage, validator)
            except ERRORS as exc:
                rejected.append({'job_id': entry.get('job_id'), 'reason': str(exc)})
                continue
            ids.add(job['job_id'])
            pairs.add(job_pair(job))
            accepted.append(job)
        used = {job[field] for job in accepted for field in ('guidance_mask', 'placement_base')
                if field in job}
        for path in (stage / 'masks').glob('*.png'):
            if str(path.relative_to(stage)) not in used:
                path.unlink()
        for path in (features, evidence):
            copy_checked(path, stage / path.name, file_sha(path))
        write_jobs(stage / 'baseline.jsonl', accepted)
        receipt = {'schema': 'r15.inputs.v1', 'validated': dict(Counter(j['category'] for j in accepted)),
                   'rejected': rejected, 'source_manifest_sha256': file_sha(manifest),
                   'files': {name: file_sha(stage / name) for name in ('baseline.jsonl', FEATURES, EVIDENCE)}}
        durable_json(stage / 'inputs.json', receipt)
    return receipt


def input_pin(bundle):
    receipt = read_json(bundle / 'inputs.json')
    names = ('baseline.jsonl', FEATURES, EVIDENCE)
    require(receipt['schema'] == 'r15.inputs.v1' and set(receipt['files']) == set(names)
            and all(file_sha(bundle / name) == receipt['files'][name] for name in names),
            'R12 input bundle checksum mismatch')
    return file_sha(bundle / 'inputs.json')


class Inventory(NamedTuple):
    validator: Validator
    sources: dict
    classify: object
    diagnostics: dict


def workspace_inventory(config):
    normals, diagnostics = normal_inventory(config.dataset, config.categories)
    split = SplitIndex(config.split)
    _, classify = evidence_classifier(config.bundle / EVIDENCE)
    sources = {item: [] for item in config.categories}
    for row in rows(config.bundle / FEATURES):
        if row['category'] not in sources:
            continue
        if int(row['width']) != 1024 or int(row['height']) != 1024:
            continue
        if max(int(row['bbox_width']), int(row['bbox_height'])) > CONFIG['crop_size']:
            continue
        if split.sha256 and split.status(row['source'], {}) != 'TRAIN_SOURCES_CONFIRMED':
            continue
        if (config.dataset / row['source']).is_file():
            sources[row['category']].append(row)
    return Inventory(Validator(config.dataset, normals, split), sources, classify, diagnostics)


def load_candidates(config):
    path = config.output / 'job_manifest.jsonl'
    jobs = read_jobs(path) if path.exists() else []
    require(all(j['category'] in config.categories for j in jobs), 'Candidate outside worker assignment')
    return jobs


def prepare_candidates(config, data, targets, *, preferred=(), stop=lambda: False):
    require(set(targets) <= set(config.categories), 'Candidate request outside worker assignment')
    cv2.setNumThreads(min(config.execution['threads'], 2))
    output = config.output
    checkpoint = output / 'candidate-state'
    checkpoint.mkdir(exist_ok=True)
    baseline = read_jobs(config.bundle / 'baseline.jsonl')
    owned = [job for job in baseline if job['category'] in config.categories]
    validator = data.validator
    jobs, rejected = [], []
    products, pairs, ids = set(), set(), set()
    caps = {key: Counter() for key in ('source', 'target')}
    preferred = set(preferred)
    prior = [read_json(path) for path in sorted(checkpoint.glob('[0-9a-f]*.json'))]
    incoming = [(j, output) for j in prior] + [(j, config.bundle) for j in owned]
    incoming.sort(key=lambda item: (item[0]['job_id'] not in preferred, item[1] != output))

    def register(job):
        jobs.append(job)
        ids.add(job['job_id'])
        products.add(product_key(job))
        pairs.add(job_pair(job))
        caps['source'][job['source_ng_mask_sha256']] += 1
        caps['target'][job_pair(job)[0]] += 1

    for entry, root in incoming:
        jid = entry['job_id']
        if jid in ids:
            continue
        require(entry['category'] in config.categories, 'Checkpoint outside worker assignment')
        try:
            require(product_key(entry) not in products and job_pair(entry) not in pairs,
                    'Duplicate normal product or target and mask')
            require(caps['source'][entry['source_ng_mask_sha256']] < 3
                    and caps['target'][job_pair(entry)[0]] < 1, 'R12 reuse cap')
            job = validated(entry, root, validator)
            register(job if root == output else portable_masks(job, root, output))
        except ERRORS as exc:
            rejected.append({'job_id': jid, 'category': entry['category'], 'reason': str(exc)})

    existing = Counter(j['category'] for j in jobs)
    report_path = output / 'candidate_report.json'
    reports = read_json(report_path)['categories'] if report_path.exists() else {}
    write_jobs(output / 'job_manifest.jsonl', jobs)
    for category, goal in targets.items():
        captures = {}
        seen = set(products)
        for capture, paths in sorted(validator.normals.items()):
            item = {'normal_capture_id': capture}
            if not capture.startswith(category + '/') or product_key(item) in seen:
                continue
            split = validator.split
            if split.sha256 and any(split.images.get(p) != 'train'
                                    or split.group(capture_key(p)[0]) in split.leaks
                                    for p in paths.values()):
                continue
            captures[capture] = paths
            seen.add(product_key(item))
        failures = {}
        if not stop() and sum(j['category'] == category for j in jobs) < goal:
            settings = parse(['fill', '--dataset', str(config.dataset), '--output', str(output),
                              '--research-root', str(config.bundle), '--target-per-class', str(goal)])
            validator.foreground_bits.cache_clear()

            def accept(job, mask):
                if stop():
                    raise InterruptedError
                path = output / 'masks' / f"{job['job_id']}.png"
                save_mask(path, mask)
                entry = {**job, 'guidance_mask': path.relative_to(output).as_posix(),
                         'guidance_mask_sha256': file_sha(path),
                         'source_ng_image_sha256': validator.sha(inside(config.dataset, source_image(job)))}
                # Candidate checkpoints are reproducible. Publish each record atomically
                # and flush the run receipt at the end of the category.
                write_json(checkpoint / f"{job['job_id']}.json", entry)
                register(entry)

            try:
                failures = dict(fill_category(category, jobs, captures, data.sources[category],
                                              data.classify, validator, settings, accept))
            except InterruptedError:
                failures = {'PAUSED': 1}
        count = sum(j['category'] == category for j in jobs)
        short = max(0, goal - count)
        reports[category] = {
            'target': goal, 'valid': count, 'shortfall': short,
            'existing': existing[category], 'augmented_this_pass': count - existing[category],
            'available_ng_masks': len(data.sources[category]),
            'distinct_ng_captures': len({capture_key(row['source'])[0] for row in data.sources[category]}),
            'available_unused_normal_products': len(captures) - (count - existing[category]),
            'additional_capacity': 'UNKNOWN' if not short or failures.get('PAUSED') or stop() else 'EXHAUSTED',
            'rejections': failures,
        }
        write_jobs(output / 'job_manifest.jsonl', jobs)
        durable_json(report_path, {'categories': reports, 'excluded': rejected})
    validator.foreground_bits.cache_clear()
    return jobs, {category: reports[category] for category in targets}
