"""Audited worker transfer, deterministic merge, and five-view export."""
from collections import Counter
import json
from pathlib import Path
import re

from ..r12 import read_jobs, write_csv, write_jobs
from ..r12_validation import SplitIndex, Validator, bounds, inside, read_mask, require
from ..r13.store import durable_json, read_json
from ..roi import file_sha
from ..types import VIEWS
from .local_candidates import (ERRORS, PARTITION, TARGET, copy_checked, normal_inventory,
                               portable_masks, product_key, publish_directory, separate_output, source_image)
from .local_run import audit_run, entries, result_dir, verify_result

GID = re.compile(r'[a-f0-9]{32}')
MASK_NOTE = 'Guide is an edit constraint; changed mask is a thresholded RGB difference. Neither establishes pixel-level defect ground truth.'
RESULT_FILES = ('generated.png', 'guidance_mask.png', 'changed_mask.png', 'result.json')


def checksums(root, excluded=()):
    return {path.relative_to(root).as_posix(): file_sha(path)
            for path in sorted(root.rglob('*')) if path.is_file() and path.name not in excluded}


def safe_id(value):
    require(isinstance(value, str) and GID.fullmatch(value), 'Invalid generation ID')
    return value


def verify_files(root, expected):
    for relative, digest in expected.items():
        path = inside(root, relative)
        require(path.is_file() and file_sha(path) == digest, f'Missing or incorrect SHA-256: {relative}')


def normal_copies(dataset, output, job):
    return {f'{v}.jpg': copy_normal(dataset, output, job, v) for v in VIEWS if v != job['target_view']}


def copy_normal(dataset, output, job, view):
    digest = job['normal_image_hashes'][view]
    copy_checked(inside(dataset, job['normal_images'][view]), output / f'{view}.jpg', digest)
    return digest


def copy_result(source, digest, output):
    source = source.resolve()
    for name in RESULT_FILES:
        copy_checked(inside(source, name), output / name, digest[name])


def package(config, run, data, output, *, materialized=False, partial=False):
    separate_output(output, config.output, config.dataset, config.bundle, config.split)
    accepted, audit = audit_run(config, run, data.validator)
    durable_json(config.output / 'audit.json', audit)
    require(audit['passed'] and not audit['failed'], 'Package requires audited results without integrity errors')
    quota = run['target_per_category']
    require(partial or all(n == quota for n in audit['counts'].values()),
            f'Package requires {quota} audited results per category')
    with publish_directory(output) as stage:
        rows = []
        for record in accepted.values():
            entry, job, result = (record[key] for key in ('entry', 'job', 'result'))
            gid = safe_id(result['generation_id'])
            source = result_dir(config.output, entry)
            folder = stage / 'results' / gid
            files = {name: result['files'][name] for name in RESULT_FILES if name != 'result.json'}
            files['result.json'] = file_sha(source / 'result.json')
            copy_result(source, files, folder)
            materialized_files = normal_copies(config.dataset, stage / 'normal' / gid, job) if materialized else {}
            rows.append({'generation_id': gid, 'job': portable_masks(job, config.output, stage),
                         'origin': entry['origin'], 'pixel_sha256': record['pixel_sha256'],
                         'files': files, 'normal_files': materialized_files,
                         'bbox': list(bounds(read_mask(folder / 'changed_mask.png'))),
                         'guidance_bbox': list(bounds(read_mask(folder / 'guidance_mask.png')))})
        write_jobs(stage / 'results.jsonl', rows)
        entries_by_id = entries(config.output)
        write_jobs(stage / 'work_manifest.jsonl', ({'job': portable_masks(job, config.output, stage), 'execution': entries_by_id.get(job['job_id'])}
                   for job in read_jobs(config.output / 'job_manifest.jsonl')))
        event_path = config.output / 'events.jsonl'
        history = (read_jobs(event_path) if event_path.exists() else [])
        write_jobs(stage / 'failure_replacement.jsonl', (event for event in history if event['event'] in {
            'FAILED_PERMANENT', 'FAILED_RETRYABLE', 'RETRY_LIMIT', 'INTERRUPTED', 'REPLACEMENT',
            'QUARANTINED', 'RESOURCE_BLOCKED', 'MISSING_COMMITTED_OUTPUT'}))
        for name in ('candidate_report.json', 'legacy_receipt.json'):
            path = config.output / name
            if path.exists():
                copy_checked(path, stage / name, file_sha(path))
        durable_json(stage / 'audit.json', audit)
        if config.split:
            copy_checked(config.split, stage / 'split.json', run['split_sha256'])
        durable_json(stage / 'package.json', {'schema': 'r15.package.v1', 'run': run,
                     'materialized': materialized, 'mask_note': MASK_NOTE, 'counts': audit['counts']})
        durable_json(stage / 'sha256.json', checksums(stage))
    return audit


def registered_files(row, materialized):
    gid = safe_id(row['generation_id'])
    require(set(row['files']) == set(RESULT_FILES), 'Invalid package result files')
    files = {f'results/{gid}/{name}': digest for name, digest in row['files'].items()}
    job = row['job']
    for key in ('guidance_mask', 'placement_base'):
        if key in job:
            digest = job[key + '_sha256']
            require(job[key] == f'masks/{digest}.png', 'Nonportable candidate mask')
            files[job[key]] = digest
    normals = {f'{v}.jpg': job['normal_image_hashes'][v] for v in VIEWS if v != job['target_view']}
    require(row['normal_files'] == (normals if materialized else {}), 'Packaged normal view mismatch')
    files.update({f'normal/{gid}/{name}': digest for name, digest in row['normal_files'].items()})
    return files


def compatible_runs(first, current):
    require(all(first[key] == current[key] for key in ('model', 'prompts', 'r12_inputs_sha256', 'split_sha256')),
            'Worker model, inference code, prompt, candidate inputs or split pin differs')


def merge(inputs, dataset, output):
    separate_output(output, dataset, *inputs)
    require(len(inputs) == 3 and len(set(inputs)) == 3, 'Provide three distinct worker packages')
    packages = {}
    for root in inputs:
        index = read_json(root / 'sha256.json')
        require({'package.json', 'results.jsonl', 'audit.json', 'work_manifest.jsonl',
                 'failure_replacement.jsonl'} <= set(index), 'Incomplete package inventory')
        metadata_files = {path: digest for path, digest in index.items() if '/' not in path}
        verify_files(root, metadata_files)
        meta = read_json(root / 'package.json')
        run = meta['run']
        worker = run['worker_id']
        require(meta['schema'] == 'r15.package.v1' and worker in PARTITION and worker not in packages
                and run['categories'] == PARTITION[worker] and run['target_per_category'] == TARGET,
                'Invalid or overlapping worker assignment')
        packages[worker] = root, index, meta
    require(set(packages) == set(PARTITION), 'All three worker IDs required')
    categories = sorted(item for group in PARTITION.values() for item in group)
    normals, _ = normal_inventory(dataset, categories)
    counts, origins = Counter(), Counter()
    accepted, quarantined, excluded = [], [], []
    seen = set()
    source_counts = Counter()
    with publish_directory(output) as stage:
        for worker, (root, index, meta) in sorted(packages.items()):
            run = meta['run']
            split_path = root / 'split.json' if run['split_sha256'] else None
            error = None
            try:
                compatible_runs(packages['1'][2]['run'], run)
                require(split_path is None or file_sha(split_path) == run['split_sha256'], 'Split pin mismatch')
                validator = Validator(dataset, normals, SplitIndex(split_path))
            except ERRORS as exc:
                error = str(exc)
            records = sorted(read_jobs(root / 'results.jsonl'), key=lambda row: str(row.get('generation_id', '')))
            for row in records:
                try:
                    require(error is None, error)
                    gid = safe_id(row['generation_id'])
                    job = row['job']
                    files = registered_files(row, meta['materialized'])
                    require(all(index.get(name) == digest for name, digest in files.items()),
                            'Result entry differs from package SHA-256 inventory')
                    verify_files(root, files)
                    folder = inside(root, f'results/{gid}')
                    result, pixels = verify_result(folder, job, root, validator, run, row['origin'], transport=True)
                    require(pixels == row['pixel_sha256'], 'Generated raster hash differs')
                    require(list(bounds(read_mask(folder / 'changed_mask.png'))) == row['bbox']
                            and list(bounds(read_mask(folder / 'guidance_mask.png'))) == row['guidance_bbox'],
                            'Bounding box differs from audited masks')
                    keys = {('job', job['job_id']), ('generation', gid), ('product', product_key(job)),
                            ('pixels', pixels), ('target', job['normal_image_hashes'][job['target_view']])}
                    require(seen.isdisjoint(keys), 'Duplicate ' + ', '.join(sorted(
                        key for key, _ in seen.intersection(keys))))
                    category = job['category']
                    if counts[category] >= TARGET:
                        excluded.append({'worker_id': worker, 'generation_id': gid, 'reason': 'OVER_QUOTA'})
                        continue
                    source_hash = job['source_ng_mask_sha256']
                    require(source_counts[source_hash] < 3, 'R12 NG source reuse cap')
                    portable = portable_masks(job, root, stage)
                    with publish_directory(stage / 'results' / gid) as destination:
                        copy_result(folder, row['files'], destination)
                    accepted.append({**row, 'job': portable, 'normal_files': {},
                                     'worker_id': worker, 'source_package_sha256': index['package.json'],
                                     'original_worker_id': result['worker_id']})
                    seen.update(keys)
                    source_counts[source_hash] += 1
                    counts[category] += 1
                    origins[row['origin']] += 1
                except ERRORS as exc:
                    quarantined.append({'worker_id': worker, 'generation_id': row.get('generation_id'),
                                        'package': str(root), 'reason': str(exc)})
        if packages['1'][2]['run']['split_sha256']:
            root, _, meta = packages['1']
            copy_checked(root / 'split.json', stage / 'split.json', meta['run']['split_sha256'])
        write_jobs(stage / 'results.jsonl', accepted)
        write_jobs(stage / 'quarantine.jsonl', quarantined)
        write_jobs(stage / 'over_quota.jsonl', excluded)
        report = {'schema': 'r15.merged.v1', 'products': len(accepted), 'counts': dict.fromkeys(categories, 0) | counts,
                  'shortfall': {item: TARGET - counts[item] for item in categories}, 'quarantined': len(quarantined),
                  'over_quota': len(excluded), 'origins': dict(origins),
                  'selection': 'Ascending generation ID within each assigned category',
                  'runs': {worker: meta['run'] for worker, (_, _, meta) in packages.items()}}
        durable_json(stage / 'merge.json', report)
        durable_json(stage / 'sha256.json', checksums(stage))
    return report


def load_approvals(path):
    require(path is not None, 'Training requires explicit visual and training approvals')
    approvals = {}
    for row in read_jobs(path):
        gid = safe_id(row['generation_id'])
        require(gid not in approvals, f'Duplicate approval: {gid}')
        require(row['quality_status'] == 'QUALITY_ACCEPTED' and row['training_approval'] == 'APPROVED'
                and isinstance(row['reviewer'], str) and row['reviewer'].strip(), 'Invalid explicit approval')
        approvals[gid] = row
    require(bool(approvals), 'No explicit approvals')
    return approvals


def export(merged, dataset, output, *, mode, use, split_path=None, approvals_path=None, partial=False):
    separate_output(output, merged, dataset, split_path, approvals_path)
    index = read_json(merged / 'sha256.json')
    require({'merge.json', 'results.jsonl'} <= set(index), 'Missing merged inventory')
    verify_files(merged, index)
    report = read_json(merged / 'merge.json')
    require(report['schema'] == 'r15.merged.v1', 'Invalid merged dataset schema')
    rows = read_jobs(merged / 'results.jsonl')
    require(partial or (len(rows) == len(PARTITION) * 10 * TARGET and not any(report['shortfall'].values())),
            'Incomplete merged dataset; use --allow-partial for verification')
    split = SplitIndex(split_path or (merged / 'split.json' if 'split.json' in index and use != 'training' else None))
    approvals = {}
    if use == 'training':
        require(split.sha256 is not None, 'Training requires an official split manifest')
        approvals = load_approvals(approvals_path)
        require(set(approvals) <= {row['generation_id'] for row in rows}, 'Approval references unknown generation')
    records = []
    with publish_directory(output) as stage:
        for row in rows:
            gid = safe_id(row['generation_id'])
            if use == 'training' and gid not in approvals:
                continue
            job = row['job']
            category, view = job['category'], job['target_view']
            require(category in PARTITION[row['worker_id']], 'Export worker assignment mismatch')
            result = read_json(inside(merged, f'results/{gid}/result.json'))
            identity = result['identity']
            digests = job['normal_image_hashes']
            source = source_image(job)
            split_status = split.status(job['source_ng_mask'], job['normal_images']) if split.sha256 else job['split_status']
            quality = result['quality_status']
            if use == 'training':
                approval = approvals[gid]
                require(split_status == 'TRAIN_SOURCES_CONFIRMED', f'Ineligible training split: {gid} ({split_status})')
                require(approval['generated_sha256'] == row['files']['generated.png']
                        and quality != 'QUALITY_REJECTED', f'Approval conflicts with audited result: {gid}')
                quality = approval['quality_status']
            verify_files(dataset, {source: job['source_ng_image_sha256'],
                                   job['source_ng_mask']: job['source_ng_mask_sha256'],
                                   **{path: digests[v] for v, path in job['normal_images'].items()}})
            product = Path('products') / category / gid
            source_folder = inside(merged, f'results/{gid}')
            views = {}
            for camera in VIEWS:
                if camera == view:
                    target = product / f'{camera}.png'
                    copy_checked(source_folder / 'generated.png', stage / target, row['files']['generated.png'])
                    views[camera] = {'root': 'export', 'path': target.as_posix(),
                                     'sha256': row['files']['generated.png']}
                elif mode == 'materialized':
                    digest = copy_normal(dataset, stage / product, job, camera)
                    views[camera] = {'root': 'export', 'path': (product / f'{camera}.jpg').as_posix(),
                                     'sha256': digest}
                else:
                    views[camera] = {'root': 'dataset', 'path': job['normal_images'][camera],
                                     'sha256': digests[camera]}
            for name in RESULT_FILES[1:3]:
                copy_checked(source_folder / name, stage / product / name, row['files'][name])
            record = {
                'category': category, 'product_id': gid, 'generation_id': gid, 'job_id': job['job_id'],
                'normal_product_id': '/'.join(product_key(job)), 'normal_capture_id': job['normal_capture_id'],
                'defect_view': view, 'defect_type': job['defect_type'], 'bbox': row['bbox'],
                'guidance_bbox': row['guidance_bbox'], 'guidance_mask': (product / 'guidance_mask.png').as_posix(),
                'changed_mask': (product / 'changed_mask.png').as_posix(), 'views': views,
                'source_ng_image': source, 'source_ng_mask': job['source_ng_mask'], 'seed': identity['seed'],
                'worker_id': row['worker_id'], 'original_worker_id': row['original_worker_id'],
                'origin': row['origin'], 'weights_fingerprint': identity['model']['weights_fingerprint'],
                'code_fingerprint': identity['model']['code_fingerprint'], 'split_status': split_status,
                'input_split_sha256': report['runs'][row['worker_id']]['split_sha256'],
                'split_sha256': split.sha256 or report['runs'][row['worker_id']]['split_sha256'],
                'normal_original_splits': {v: split.images.get(p, 'UNKNOWN') for v, p in job['normal_images'].items()},
                'ng_original_split': split.images.get(source, 'UNKNOWN'), 'visibility_status': job['visibility_status'],
                'evidence_level': job['evidence_level'], 'integrity_status': result['integrity_status'],
                'quality_status': quality, 'training_approval': 'APPROVED' if use == 'training' else 'BLOCKED',
                'training_reviewer': approvals[gid]['reviewer'] if use == 'training' else None,
                'hashes': {'normal': digests, 'ng_image': job['source_ng_image_sha256'],
                           'ng_mask': job['source_ng_mask_sha256'], 'generated': row['files']['generated.png'],
                           'guidance': row['files']['guidance_mask.png'], 'changed': row['files']['changed_mask.png']},
            }
            records.append(record)
        require(bool(records), 'No eligible results to export')
        write_jobs(stage / 'manifest.jsonl', records)
        write_csv(stage / 'manifest.csv', [{key: json.dumps(value, sort_keys=True)
                  if isinstance(value, (dict, list)) else value for key, value in row.items()} for row in records])
        summary = {'mode': mode, 'use': use, 'products': len(records), 'views': len(records) * len(VIEWS),
                   'generated_images': len(records), 'normal_images': len(records) * (len(VIEWS) - 1),
                   'counts': dict(Counter(row['category'] for row in records)), 'mask_note': MASK_NOTE}
        durable_json(stage / 'export.json', summary)
        durable_json(stage / 'sha256.json', checksums(stage))
    return summary
