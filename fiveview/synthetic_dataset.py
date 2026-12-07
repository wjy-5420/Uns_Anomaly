"""Verify and extend the materialized Real-IAD Synthetic dataset."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .r12 import read_jobs, write_csv, write_jobs
from .r12_validation import SplitIndex, Validator, bounds, capture_key, inside, read_mask, require, rgb
from .r13.store import durable_json, machine_lock, pixels, raster, read_json, sync_dir
from .r15.local_candidates import (CAMPAIGN_WORKER, ERRORS, FIRST15, PARTITION, normal_inventory,
                                   product_key, publish_directory, separate_output, source_image)
from .r15.local_exchange import registered_files, safe_id, verify_files
from .r15.local_run import verify_result
from .roi import file_sha
from .types import CODES, VIEWS

CATEGORIES = sorted(item for group in PARTITION.values() for item in group)
PRODUCT_ID = re.compile(r'product_[0-9]{6,}')
MANIFEST = 'dataset_manifest.jsonl'
SCHEMA = 'real-iad-synthetic.v1'


def summary(rows):
    categories = Counter(row['category'] for row in rows)
    return {'schema': SCHEMA, 'categories_total': len(CATEGORIES), 'all_categories': CATEGORIES,
            'categories_with_products': len(categories), 'products_by_category': dict.fromkeys(CATEGORIES, 0) | categories,
            'products_by_defect_type': dict(Counter(row['defect_type'] for row in rows)),
            'defective_images_by_view': dict(Counter(row['defect_view'] for row in rows)),
            'products': len(rows), 'images': 5 * len(rows), 'normal_images': 4 * len(rows),
            'defective_images': len(rows), 'guidance_masks': len(rows), 'changed_masks': len(rows),
            'new_generated_images': sum(row['origin'] == 'new' for row in rows),
            'reused_generated_images': sum(row['origin'] == 'reused' for row in rows),
            'training_approved': sum(row['training_approval'] == 'APPROVED' for row in rows),
            'integrity_passed': len(rows), 'source_dataset': 'Real-IAD',
            'next_product_number': max(int(row['product_id'].split('_')[1]) for row in rows) + 1}


def csv_fields(row):
    return {key: (json.dumps(value, ensure_ascii=False, sort_keys=True)
                  if isinstance(value, (dict, list)) else '' if value is None else str(value))
            for key, value in row.items()}


def write_manifests(root, rows):
    write_jobs(root / MANIFEST, rows)
    write_csv(root / 'dataset_manifest.csv', [csv_fields(row) for row in rows])
    durable_json(root / 'dataset_summary.json', summary(rows))


def unique(rows, images):
    for field in ('product_id', 'job_id', 'generation_id', 'source_normal_product_id'):
        require(len({row[field] for row in rows}) == len(rows), f'Duplicate {field}')
    require(len(set(images)) == len(rows), 'Duplicate generated pixels')
    require(len({row['model_fingerprint'] for row in rows}) == 1, 'Mixed model weights')


def product_prefix(row):
    require(PRODUCT_ID.fullmatch(row['product_id']) and row['category'] in CATEGORIES
            and row['defect_type'] in CODES and row['defect_view'] in VIEWS,
            'Invalid product ID, category, defect code or view')
    safe_id(row['generation_id'])
    require(re.fullmatch('[0-9a-f]{24}', row['job_id']), 'Invalid Job ID')
    return f"{row['category']}/{row['defect_type']}/{row['product_id']}"


def verify_product(root, dataset, row):
    prefix = product_prefix(row)
    metadata = f'{prefix}/metadata.json'
    require(row['metadata_path'] == metadata and read_json(inside(root, metadata)) == row,
            'Product metadata differs from manifest')
    require(row['integrity_status'] == 'INTEGRITY_PASSED' and row['image_resolution'] == [1024, 1024],
            'Invalid integrity status or resolution')
    require(row['change_threshold'] == 2 and set(row['views']) == set(VIEWS), 'Invalid change policy or missing views')
    require(type(row['seed']) is int and 0 <= row['seed'] < 2**63
            and all(re.fullmatch('[a-f0-9]{64}', row[k]) for k in ('model_fingerprint', 'code_fingerprint')),
            'Missing inference provenance')
    defect = row['defect_view']
    normal_id = row['source_capture_set'].split('/')
    require(len(normal_id) == 5 and normal_id[:3] == [row['category'], 'OK', 'OK']
            and row['source_normal_product_id'] == f'{normal_id[0]}/{normal_id[3]}', 'Normal product identity mismatch')
    expected_names = {'masks', 'metadata.json'}
    for view, data in row['views'].items():
        target = view == defect
        name = f"{view}.{'png' if target else 'jpg'}"
        require(data['path'] == f'{prefix}/{name}' and data['label'] == ('NG' if target else 'OK'),
                'Invalid view layout or label')
        expected_names.add(name)
        image = inside(root, data['path'])
        normal = inside(dataset, data['source_relative_path'])
        require(capture_key(data['source_relative_path']) == (row['source_capture_set'], view),
                'Original view belongs to a different capture')
        require(not (root / data['path']).is_symlink() and file_sha(image) == data['sha256'], 'View SHA-256 mismatch')
        if target:
            require(file_sha(normal) == data['source_sha256'], 'Original defect view hash mismatch')
            original = rgb(normal)
            generated = raster(image)
        else:
            require(os.path.samestat(image.stat(), normal.stat()) and data['sha256'] == data['source_sha256'],
                    f'Expected original hardlink: {data["path"]}')
            with Image.open(image) as im:
                require(im.mode == 'RGB' and im.format == 'JPEG' and im.size == (1024, 1024), 'Invalid normal JPEG')
                im.load()
    require({p.name for p in inside(root, prefix).iterdir()} == expected_names, 'Unexpected product files')
    require(set(row['masks']) == {'guidance', 'changed'}, 'Missing mask metadata')
    masks = {}
    names = set()
    for kind, data in row['masks'].items():
        name = f'{defect}_{kind}.png'
        names.add(name)
        require(data['path'] == f'{prefix}/masks/{name}', 'Incorrect mask path')
        path = inside(root, data['path'])
        require(not (root / data['path']).is_symlink() and file_sha(path) == data['sha256'], 'Mask SHA-256 mismatch')
        masks[kind] = read_mask(path)
        require(masks[kind].shape == (1024, 1024) and list(bounds(masks[kind])) == data['bbox'], 'Invalid mask or bbox')
    require({p.name for p in inside(root, f'{prefix}/masks').iterdir()} == names, 'Unexpected mask files')
    require(original.shape == (1024, 1024, 3) and row['bbox'] == row['masks']['changed']['bbox'],
            'Invalid source shape or changed bbox')
    changed, _ = pixels(original, generated, masks['guidance'], row['change_threshold'])
    require(np.array_equal(changed, masks['changed']), 'Changed mask differs from generated pixels')
    ng = row['source_ng_reference']
    ng_capture, ng_view = capture_key(ng['mask'])
    require(ng_capture.split('/')[:3] == [row['category'], 'NG', row['defect_type']]
            and ng_view == defect and ng['image'] == str(Path(ng['mask']).with_suffix('.jpg')), 'Invalid NG provenance')
    verify_files(dataset, {ng[k]: ng[k + '_sha256'] for k in ('mask', 'image')})
    return sha256(generated.tobytes()).hexdigest()


def audit(root, dataset):
    require(not (root / '.append-transaction').exists(), 'Finish the pending append before auditing')
    rows = read_jobs(root / MANIFEST)
    require(bool(rows), 'Empty final dataset')
    with (root / 'dataset_manifest.csv').open(newline='') as stream:
        require(list(csv.DictReader(stream)) == [csv_fields(row) for row in rows], 'CSV and JSONL differ')
    require(read_json(root / 'dataset_summary.json') == summary(rows), 'Dataset summary differs from manifest')
    require({p.name for p in root.iterdir() if p.is_dir()} == set(CATEGORIES), 'Category directory set differs')
    images = [verify_product(root, dataset, row) for row in rows]
    unique(rows, images)
    actual = {p.relative_to(root).as_posix() for cat in CATEGORIES for p in (root / cat).glob('*/*')}
    require(actual == {product_prefix(row) for row in rows}, 'Unexpected or missing product directories')
    return rows, images


def link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    require(source.stat().st_dev == destination.parent.stat().st_dev, f'Hardlinks require one filesystem: {source}')
    os.link(source, destination, follow_symlinks=False)


def package_products(package, dataset):
    index = read_json(package / 'sha256.json')
    verify_files(package, {name: index[name] for name in ('package.json', 'results.jsonl', 'audit.json')})
    meta = read_json(package / 'package.json')
    run = meta['run']
    assignment = FIRST15 if run['worker_id'] == CAMPAIGN_WORKER else PARTITION[run['worker_id']]
    require(meta['schema'] == 'r15.package.v1' and run['categories'] == assignment, 'Invalid worker assignment')
    entries = sorted(read_jobs(package / 'results.jsonl'),
                     key=lambda row: (row['job']['category'], row['job']['defect_type'], row['generation_id']))
    counts = Counter(row['job']['category'] for row in entries)
    require(bool(entries) and set(counts) <= set(assignment)
            and counts == Counter({k: v for k, v in meta['counts'].items() if v}), 'Package category counts differ')
    path = package / 'split.json' if run['split_sha256'] else None
    split = SplitIndex(path)
    require(split.sha256 == run['split_sha256'], 'Source split pin mismatch')
    normals, _ = normal_inventory(dataset, counts)
    validator = Validator(dataset, normals, split)
    for row in entries:
        files = registered_files(row, meta['materialized'])
        require(all(index.get(name) == digest for name, digest in files.items()), 'Result differs from SHA-256 inventory')
        verify_files(package, files)
        folder = inside(package, f"results/{safe_id(row['generation_id'])}")
        result, decoded = verify_result(folder, row['job'], package, validator, run, row['origin'], transport=True)
        require(row['pixel_sha256'] == decoded, 'Package raster hash mismatch')
        yield row, result, decoded, folder, run


def materialize(package, dataset, output, existing=None):
    separate_output(output, dataset, package, existing)
    prior, hashes = audit(existing, dataset) if existing else ([], [])
    existing_categories = {row['category'] for row in prior}
    next_number = summary(prior)['next_product_number'] if prior else 1
    with publish_directory(output) as stage:
        rows = []
        for cat in CATEGORIES:
            (stage / cat).mkdir()
        for entry, result, decoded, folder, run in package_products(package, dataset):
            job = entry['job']
            cat, defect = job['category'], job['target_view']
            require(cat not in existing_categories, f'Existing category must be kept intact: {cat}')
            pid = f'product_{next_number + len(rows):06d}'
            prefix = f"{cat}/{job['defect_type']}/{pid}"
            views, masks = {}, {}
            for view in VIEWS:
                source_rel = job['normal_images'][view]
                source_sha = job['normal_image_hashes'][view]
                target = view == defect
                path = f"{prefix}/{view}.{'png' if target else 'jpg'}"
                source = folder / 'generated.png' if target else inside(dataset, source_rel)
                link(source, stage / path)
                views[view] = {'path': path, 'sha256': entry['files']['generated.png'] if target else source_sha,
                               'label': 'NG' if target else 'OK', 'resolution': [1024, 1024],
                               'source_relative_path': source_rel, 'source_sha256': source_sha}
            for key, name in (('guidance', 'guidance_mask.png'), ('changed', 'changed_mask.png')):
                path = f'{prefix}/masks/{defect}_{key}.png'
                link(folder / name, stage / path)
                masks[key] = {'path': path, 'sha256': entry['files'][name],
                              'bbox': entry['guidance_bbox' if key == 'guidance' else 'bbox']}
            identity = result['identity']
            row = {'product_id': pid, 'category': cat, 'defect_type': job['defect_type'], 'defect_view': defect,
                   'source_normal_product_id': '/'.join(product_key(job)), 'source_capture_set': job['normal_capture_id'],
                   'source_ng_reference': {'image': source_image(job), 'image_sha256': job['source_ng_image_sha256'],
                                           'mask': job['source_ng_mask'], 'mask_sha256': job['source_ng_mask_sha256']},
                   'job_id': job['job_id'], 'generation_id': entry['generation_id'], 'seed': identity['seed'],
                   'model_fingerprint': identity['model']['weights_fingerprint'],
                   'code_fingerprint': identity['model']['code_fingerprint'], 'worker_id': run['worker_id'],
                   'original_worker_id': result['worker_id'], 'origin': entry['origin'],
                   'metadata_path': f'{prefix}/metadata.json', 'views': views, 'masks': masks, 'bbox': entry['bbox'],
                   'change_threshold': identity['threshold'], 'image_resolution': [1024, 1024],
                   'source_split_status': job['split_status'], 'source_split_sha256': run['split_sha256'],
                   'integrity_status': result['integrity_status'], 'quality_status': result['quality_status'],
                   'training_approval': result['training_approval'], 'visibility_status': job['visibility_status'],
                   'evidence_level': job['evidence_level'], 'candidate_origin': job['origin'],
                   'package_result_sha256': entry['files']['result.json']}
            durable_json(stage / row['metadata_path'], row)
            require(verify_product(stage, dataset, row) == decoded, 'Materialized raster differs from package')
            rows.append(row)
            hashes.append(decoded)
        unique(prior + rows, hashes)
        write_manifests(stage, rows)
    return summary(rows)


def append(addition, dataset, output):
    separate_output(output, dataset, addition)
    require(output.is_dir(), 'Existing materialized dataset required')
    transaction = output / '.append-transaction'
    with machine_lock(output / '.synthetic.lock'):
        incoming, hashes = audit(addition, dataset)
        additions = sorted({row['category'] for row in incoming})
        if transaction.exists():
            plan = read_json(transaction)
            require(plan['incoming'] == incoming, 'Pending append requires the original addition')
            combined = plan['combined']
        else:
            current, prior_hashes = audit(output, dataset)
            require(not set(additions).intersection(row['category'] for row in current),
                    'Append accepts only empty categories')
            combined = current + incoming
            unique(combined, prior_hashes + hashes)
            durable_json(transaction, {'incoming': incoming, 'combined': combined})
        # Existing products and source packages stay in place. The transaction can be replayed
        # if publication was interrupted after one of the category renames.
        for category in additions:
            target = output / category
            expected = [row for row in incoming if row['category'] == category]
            if any(target.iterdir()):
                actual = {p.relative_to(output).as_posix() for p in target.glob('*/*/metadata.json')}
                require(actual == {r['metadata_path'] for r in expected}, 'Append category unexpectedly occupied')
            else:
                with TemporaryDirectory(prefix=f'.{output.name}-{category}-', dir=output.parent) as temp:
                    staged = Path(temp) / category
                    shutil.copytree(addition / category, staged, copy_function=os.link)
                    sync_dir(staged)
                    staged.rename(target)
                sync_dir(output)
            for row in expected:
                verify_product(output, dataset, row)
        write_manifests(output, combined)
        transaction.unlink()
        sync_dir(output)
    return summary(combined)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('verify', 'materialize', 'append'):
        cmd = commands.add_parser(name)
        cmd.add_argument('--dataset', required=True, type=Path)
        cmd.add_argument('--output', required=True, type=Path)
        if name == 'materialize':
            cmd.add_argument('--package', required=True, type=Path)
            cmd.add_argument('--existing', type=Path)
        if name == 'append':
            cmd.add_argument('--addition', required=True, type=Path)
    args = parser.parse_args(argv)
    path = lambda p: p.expanduser().resolve() if p is not None else None
    try:
        dataset, output = path(args.dataset), path(args.output)
        if args.command == 'verify':
            rows, _ = audit(output, dataset)
            result = summary(rows)
        elif args.command == 'materialize':
            result = materialize(path(args.package), dataset, output, path(args.existing))
        else:
            result = append(path(args.addition), dataset, output)
        print(json.dumps({'status': 'PASS', **result}, ensure_ascii=False, indent=2))
        return 0
    except ERRORS as exc:
        print(json.dumps({'status': 'FAIL', 'reason': str(exc)}), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
