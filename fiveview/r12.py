"""Prepare class-balanced Real-IAD single-view jobs without running Diffusion."""
import argparse
from collections import Counter, defaultdict, deque
import csv
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import resource
import shutil
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from .anomalyany_cpu import validate_edit_input
from .experiment import experiment_lock
from .roi import file_sha
from .r12_research import (diffusion_audit, evidence_classifier, import_row, index_dataset,
                           read_json, r11_placements, rows)
from .r12_validation import (CONFIG, MAX_PLACEMENT_OFFSET, ORIGINAL, SCHEMA, VISIBILITY,
                             SplitIndex, Validator, bounds, crop_for, inside, mask_digest,
                             read_mask, require, transform, translate)


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def stable_key(*values):
    return hashlib.sha256(encode(values).encode()).hexdigest()


def atomic_text(path, text):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def write_json(path, obj):
    atomic_text(path, json.dumps(obj, indent=2, sort_keys=True) + '\n')


def read_jobs(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def reusable_validation(path, manifest, dataset, split):
    if not path.is_file():
        return False
    receipt = read_json(path)
    return (receipt.get('rejected_records') == 0 and receipt.get('manifest_sha256') == file_sha(manifest)
            and receipt.get('dataset_root') == str(dataset) and receipt.get('split_sha256') == split.sha256)


def write_jobs(path, jobs):
    atomic_text(path, ''.join(encode(job) + '\n' for job in jobs))


def write_csv(path, records):
    if not records:
        atomic_text(path, '')
        return
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def job_pair(job):
    return (job['normal_image_hashes'][job['target_view']], job['guidance_pixel_sha256'])


def validate_batch(batch, function, *, already=()):
    valid, failed = [], []
    ids = {j['job_id'] for j in already}
    pairs = {job_pair(j) for j in already}
    for jid, record in batch:
        try:
            require(jid not in ids, 'DUPLICATE_JOB_ID')
            job = function(record)
            pair = job_pair(job)
            require(pair not in pairs, 'DUPLICATE_TARGET_AND_MASK')
        except (OSError, KeyError, IndexError, TypeError, ValueError) as exc:
            failed.append({'job_id': jid, 'reason': str(exc)})
            continue
        valid.append(job)
        ids.add(jid)
        pairs.add(pair)
    return valid, failed


def load_archives(research, out, validator, features, classifier, categories, *, full_audit=False):
    results = research / 'results'
    placement, parents, missing = r11_placements(results / 'r11_placement')
    features_by_path = {r['source']: r for r in features}
    augmentation_dir = results / 'r12_augmentation'
    d1_dir, d2_dir = (results / folder for folder in ('r12_balance50', 'r12_balanced50'))
    base = rows(d1_dir / 'manifest.csv')
    d2_file = d2_dir / 'manifest.csv'
    # The original script writes its report after closing the manifest.
    d2_ready = d2_file.is_file() and (d2_dir / 'balance_report.csv').is_file()
    balanced = rows(d2_file) if d2_ready else []
    d2_by_id = {r['candidate_id']: r for r in balanced}
    base_ids = {r['candidate_id'] for r in base}
    d2_pngs = {p.stem: p for p in (d2_dir / 'masks').glob('*.png')}
    declared_d2_ids = set(d2_by_id) if d2_ready else base_ids
    d1_copy_hashes = sum(file_sha(d2_pngs[r['candidate_id']]) == r['placed_mask_sha256']
                         for r in base if r['candidate_id'] in d2_pngs)

    def normalize(row, *, directory, origin):
        parent = row['parent_id'] != row['candidate_id']
        feature = features_by_path[row['source']]
        require(feature['sha256'] == row['sha256'], 'SOURCE_FEATURE_HASH_MISMATCH')
        level = 'A' if parent else classifier(feature)
        return validator.validate(import_row(row, directory, parents, level, origin=origin))

    def check(records, *, directory, origin, already=()):
        return validate_batch(((r['candidate_id'], r) for r in records if r['category'] in categories),
                              partial(normalize, directory=directory, origin=origin), already=already)

    existing, failed_d1 = check(base, directory=augmentation_dir, origin='R12-D1')
    existing_by_id = {j['job_id']: j for j in existing}
    d2_conflicts = []
    d2_confirmed = {}
    for old in base if d2_ready else []:
        jid = old['candidate_id']
        if old['category'] not in categories:
            continue
        current = d2_by_id.get(jid)
        try:
            require(current is not None, 'D2_BASE_ROW_MISSING')
            require(all(current[k] == v for k, v in old.items() if k != 'mask'),
                    'D2_BASE_ROW_CHANGED')
            copied = inside(d2_dir, current['mask'])
            require(file_sha(copied) == old['placed_mask_sha256'], 'D2_BASE_MASK_CHANGED')
            d2_confirmed[jid] = str(copied)
        except (KeyError, OSError, ValueError) as exc:
            d2_conflicts.append({'job_id': jid, 'reason': str(exc)})
    extra, failed_d2 = check((r for r in balanced if r['candidate_id'] not in base_ids),
                             directory=d2_dir, origin='R12-D2', already=existing)
    archive = {
        'r11_placement_rows': len(placement), 'r11_placement_masks': len(parents),
        'r11_placement_missing_masks': missing,
        'r12_augmentation_rows': len(rows(augmentation_dir / 'manifest.csv')),
        'r12_d1_rows': len(base), 'r12_d1_valid': len(existing),
        'r12_d2_state': 'COMPLETE_SNAPSHOT' if d2_ready else 'NO_COMPLETE_SNAPSHOT',
        'r12_d2_rows': len(balanced), 'r12_d2_png_files': len(d2_pngs),
        'r12_d2_unique_ids': len(d2_by_id),
        'r12_d2_base_png_hash_matches': d1_copy_hashes,
        'r12_d2_unregistered_png_count': len(d2_pngs.keys() - declared_d2_ids),
        'r12_d2_missing_png': sorted(r['mask'] for r in balanced if not (d2_dir / r['mask']).is_file()),
        'r12_d2_base_matches': len(d2_confirmed),
        'r12_d2_base_valid_matches': len(existing_by_id.keys() & d2_confirmed.keys()),
        'r12_d2_new_valid': len(extra),
        'r12_d1_failures': failed_d1, 'r12_d2_failures': failed_d2,
        'r12_d2_copy_conflicts': d2_conflicts,
    }
    if full_audit:
        variants, bad = check(rows(augmentation_dir / 'manifest.csv'),
                              directory=augmentation_dir, origin='R12-A/B')
        archive['r12_augmentation_valid'] = len(variants)
        archive['r12_augmentation_recheck_failures'] = bad
        archive['r12_augmentation_original_rejections'] = dict(
            Counter(r['reason'] for r in rows(augmentation_dir / 'rejected.csv')))
        archive['r11_diffusion'] = diffusion_audit(validator.dataset, results / 'r11_generation', parents)
    write_json(out / 'archive_audit.json', archive)
    return existing + extra, archive


def group_inventory(normals, features):
    normal_groups, sources = defaultdict(dict), defaultdict(list)
    for key, paths in normals.items():
        normal_groups[key.split('/')[0]][key] = paths
    for row in features:
        if (int(row['width']) == int(row['height']) == 1024
                and max(int(row['bbox_width']), int(row['bbox_height'])) <= CONFIG['crop_size']):
            sources[row['category']].append(row)
    return normal_groups, sources


def counts_for(jobs):
    return {
        'source': Counter(j['source_ng_mask_sha256'] for j in jobs),
        'capture': Counter(j['normal_capture_id'] for j in jobs),
        'target': Counter(j['normal_image_hashes'][j['target_view']] for j in jobs),
        'path_target': Counter(j['normal_images'][j['target_view']] for j in jobs),
        'type': Counter(j['defect_type'] for j in jobs),
        'view': Counter(j['target_view'] for j in jobs),
    }


def plan(jobs, categories, normal_groups, sources, args):
    counts = counts_for(jobs)
    per_category = Counter(j['category'] for j in jobs)
    records = []
    for category in categories:
        have = per_category[category]
        needed = max(args.target_per_class - have, 0)
        masks = {r['sha256'] for r in sources[category]}
        captures = normal_groups[category]
        source_slots = sum(max(args.max_source_reuse - counts['source'][sha], 0) for sha in masks)
        capture_slots = sum(
            min(max(args.max_normal_reuse - counts['capture'][key], 0),
                sum(max(args.max_target_reuse - counts['path_target'][p], 0) for p in paths.values()))
            for key, paths in captures.items())
        estimate = min(needed, source_slots, capture_slots)
        records.append({
            'category': category, 'target': args.target_per_class, 'validated': have,
            'open_jobs': needed, 'new_unique_masks_preferred': needed,
            'new_unique_captures_preferred': needed,
            'min_unused_masks_at_caps': max(0, math.ceil((needed - sum(
                max(args.max_source_reuse - counts['source'][sha], 0)
                for sha in masks if counts['source'][sha])) / args.max_source_reuse)),
            'min_unused_captures_at_caps': max(0, math.ceil((needed - sum(
                max(args.max_normal_reuse - counts['capture'][key], 0)
                for key in captures if counts['capture'][key])) / args.max_normal_reuse)),
            'unused_masks': sum(not counts['source'][sha] for sha in masks),
            'unused_captures': sum(not counts['capture'][key] for key in captures),
            'source_slots_upper_bound': source_slots, 'capture_slots_upper_bound': capture_slots,
            'additional_jobs_upper_bound': estimate, 'capacity_shortfall_min': needed - estimate,
        })
    return records


def recipes(code, maximum):
    yield ORIGINAL
    alternatives = [('shift_right', 0, 1, 8, 0), ('shift_left', 0, 1, -8, 5)]
    if code in {'HS', 'ZW', 'QS'}:
        alternatives += [('small', 0, .9, 0, 0), ('large', 0, 1.1, 0, 0)]
    if code == 'HS':
        alternatives += [('rotate_left', 10, 1, 0, 0), ('rotate_right', -10, 1, 0, 0)]
    for name, angle, scale, dx, dy in alternatives[:maximum]:
        yield dict(variant=name, angle=angle, scale=scale, dx=dx, dy=dy)


def mask_options(mask, code, maximum):
    # Latent size matches the actual edit path. Dummy RGB does not allocate a model.
    size = CONFIG['crop_size']
    for recipe in recipes(code, maximum):
        try:
            candidate = transform(mask, recipe)
            require(.75 <= candidate.sum() / mask.sum() <= 1.25, 'AUGMENTATION_AREA_RATIO')
            crop = crop_for(candidate)
            x0, y0, x1, y1 = crop
            validate_edit_input(np.zeros((size, size, 3), dtype=np.uint8), candidate[y0:y1, x0:x1],
                                CONFIG['size'], CONFIG['steps'], CONFIG['edit_fraction'])
        except ValueError:
            continue
        yield candidate, crop, recipe


def local_offset(mask, packed, limit):
    """Find the nearest full-mask fit within a bounded neighborhood."""
    x0, y0, x1, y1 = bounds(mask)
    h, w = mask.shape
    left, right = max(0, x0 - limit), min(w, x1 + limit)
    top, bottom = max(0, y0 - limit), min(h, y1 + limit)
    pixels = np.arange(top, bottom)[:, None] * w + np.arange(left, right)
    window = ((packed[pixels // 8] >> (pixels % 8)) & 1).astype(np.float32)
    shape = mask[y0:y1, x0:x1].astype(np.float32)
    response = cv2.matchTemplate(window, shape, cv2.TM_CCORR)
    yy, xx = np.where(response >= shape.sum() - .25)
    candidates = sorted(((x + left - x0, y + top - y0) for x, y in zip(xx, yy)),
                        key=lambda d: (d[0] ** 2 + d[1] ** 2, d))
    if candidates and math.hypot(*candidates[0]) <= limit:
        return [int(v) for v in candidates[0]]
    return None


def placements(mask, crop, options, captures, view, validator, args, rejects):
    exact_pixels = np.flatnonzero(mask)
    nearby = []
    for key in options[:args.max_attempts]:
        paths = captures[key]
        target_path = inside(validator.dataset, paths[view])
        try:
            shape, bits = validator.foreground_bits(target_path)
            require(shape == mask.shape, 'NORMAL_TARGET_RESOLUTION_MISMATCH')
        except (ValueError, OSError) as exc:
            rejects[str(exc)] += 1
            continue
        if ((bits[exact_pixels // 8] >> (exact_pixels % 8)) & 1).all():
            yield key, paths, target_path, mask, crop, [0, 0]
        elif args.max_placement_offset:
            nearby.append((key, paths, target_path, bits))
        else:
            rejects['APPROX_FOREGROUND_REJECTED'] += 1
    for key, paths, target_path, bits in nearby:
        offset = local_offset(mask, bits, args.max_placement_offset)
        if offset is None:
            rejects['APPROX_FOREGROUND_NO_LOCAL_FIT'] += 1
            continue
        shifted = translate(mask, *offset)
        yield key, paths, target_path, shifted, crop_for(shifted), offset


def fill_category(category, existing, captures, sources, classifier, validator, args, accept,
                  *, failed_sources=(), remember_failure=None):
    current = [j for j in existing if j['category'] == category]
    rejects = Counter()
    if len(current) >= args.target_per_class:
        return rejects
    tally = counts_for(current)
    shared_tally = counts_for(existing)
    tally.update({key: shared_tally[key] for key in ('source', 'capture', 'target')})
    ids = {j['job_id'] for j in existing}
    seen = {job_pair(j) for j in existing}
    pool = defaultdict(list)
    for row in sources:
        pool[classifier(row), row['defect_type'], row['view']].append(row)
    for group in pool.values():
        group.sort(key=lambda row: (
            (int(row.get('bbox_width', '1')) * int(row.get('bbox_height', '1'))).bit_length(),
            stable_key(args.seed, row['source'])))
    native = sorted(captures, key=lambda key: stable_key(args.seed, key))
    limit_type = math.ceil(args.max_type_fraction * args.target_per_class)
    limit_view = math.ceil(args.max_view_fraction * args.target_per_class)
    for reuse in range(args.max_source_reuse):
        pressure = Counter()
        remaining = {}
        for key, group in pool.items():
            pressure[key] = sum(f"{reuse}:{row['source']}" in failed_sources for row in group)
            remaining[key] = deque(row for row in group if tally['source'][row['sha256']] == reuse
                                   and f"{reuse}:{row['source']}" not in failed_sources)
        remaining = {key: group for key, group in remaining.items() if group}
        while remaining and len(current) < args.target_per_class:
            group = min(remaining, key=lambda k: (k[0], tally['type'][k[1]] + pressure[k] // 2,
                                                 tally['view'][k[2]] + pressure[k] // 2, k))
            level, _, _ = group
            source = remaining[group].popleft()
            if not remaining[group]:
                del remaining[group]
            path, sha, view, code = (source[k] for k in ('source', 'sha256', 'view', 'defect_type'))
            attempt_key = f'{reuse}:{path}'
            if tally['source'][sha] != reuse or attempt_key in failed_sources:
                continue
            if tally['type'][code] >= limit_type or tally['view'][view] >= limit_view:
                rejects['CONCENTRATION_CAP'] += 1
                continue
            try:
                source_path = inside(validator.dataset, path)
                require(validator.sha(source_path) == sha, 'SOURCE_HASH_MISMATCH')
                original = validator.source_mask(source_path)
                require(original.shape == (1024, 1024) and int(original.sum()) == int(source['area']),
                        'SOURCE_FEATURE_MASK_MISMATCH')
            except (ValueError, OSError) as exc:
                rejects[str(exc)] += 1
                pressure[group] += 1
                if remember_failure is not None:
                    remember_failure(attempt_key)
                continue
            options = sorted((key for key in native if tally['capture'][key] < args.max_normal_reuse),
                             key=lambda key: (tally['capture'][key], stable_key(sha, key)))
            placed = False
            for mask, crop, recipe in mask_options(original, code, args.max_augmentations):
                for key, paths, target_path, placed_mask, placed_crop, offset in placements(
                        mask, crop, options, captures, view, validator, args, rejects):
                    digest = mask_digest(placed_mask)
                    try:
                        target = validator.sha(target_path)
                        require(tally['target'][target] < args.max_target_reuse, 'TARGET_CAP')
                        require((target, digest) not in seen, 'DUPLICATE_TARGET_AND_MASK')
                        jid = stable_key(SCHEMA, sha, digest, target, view, code)[:24]
                        require(jid not in ids, 'DUPLICATE_JOB_ID')
                        job = {
                            'schema_version': SCHEMA, 'job_id': jid, 'category': category,
                            'defect_type': code, 'target_view': view, 'normal_capture_id': key,
                            'normal_images': paths,
                            'normal_image_hashes': {v: validator.sha(inside(validator.dataset, p))
                                                    for v, p in paths.items()},
                            'source_ng_mask': path, 'source_ng_mask_sha256': sha,
                            'guidance_pixel_sha256': digest, 'mask_area': int(placed_mask.sum()),
                            'crop': placed_crop, 'augmentation': recipe, 'placement_offset': offset,
                            'evidence_level': level,
                            'location_id': 'OBSERVED_NG_COORDINATES', 'visibility_status': VISIBILITY,
                            'generation_config': CONFIG, 'seed': args.seed, 'origin': 'R12-INTEGRATED',
                        }
                        job = validator.validate(job, placed_mask)
                    except (ValueError, OSError) as exc:
                        rejects[str(exc)] += 1
                        continue
                    accept(job, placed_mask)
                    ids.add(jid)
                    seen.add((target, digest))
                    current.append(job)
                    for label, value in (('source', sha), ('capture', key), ('target', target),
                                         ('type', code), ('view', view)):
                        tally[label][value] += 1
                    placed = True
                    break
                if placed:
                    break
            if not placed:
                rejects['SOURCE_WITHOUT_VALID_PLACEMENT'] += 1
                pressure[group] += 1
                if remember_failure is not None:
                    remember_failure(attempt_key)
    if len(current) < args.target_per_class:
        rejects['REMAINING_SHORTFALL'] = args.target_per_class - len(current)
    return rejects


def save_mask(path, mask):
    tmp = path.with_suffix('.tmp.png')
    Image.fromarray(mask.astype(np.uint8) * 255).save(tmp)
    tmp.replace(path)


def materialize_guidance(out, jobs):
    folder = out / 'masks'
    folder.mkdir(exist_ok=True)
    for job in jobs:
        src = Path(job['guidance_mask'])
        dest = folder / f"{job['job_id']}.png"
        if src != dest:
            if not dest.is_file() or file_sha(dest) != job['guidance_mask_sha256']:
                tmp = dest.with_suffix('.tmp.png')
                shutil.copyfile(src, tmp)
                require(file_sha(tmp) == job['guidance_mask_sha256'], 'GUIDANCE_CHANGED_DURING_EXPORT')
                tmp.replace(dest)
            job['guidance_mask'] = str(dest)


def contact_sheets(out, dataset, jobs):
    from PIL import ImageDraw
    folder = out / 'contact_sheets'
    folder.mkdir(exist_ok=True)
    selected = {}
    for job in jobs:
        current = selected.setdefault(job['category'], job)
        if any(job.get('placement_offset', (0, 0))) and not any(current.get('placement_offset', (0, 0))):
            selected[job['category']] = job
    for category, j in sorted(selected.items()):
        target = dataset / j['normal_images'][j['target_view']]
        source = read_mask(dataset / j['source_ng_mask'], source=True)
        guide = read_mask(Path(j['guidance_mask']))
        with Image.open(target) as img:
            normal = np.asarray(img.convert('RGB'))
        overlay = normal.copy()
        overlay[guide] = (normal[guide] * .35 + np.array([255, 55, 25]) * .65).astype(np.uint8)
        x0, y0, x1, y1 = j['crop']
        tile = 240
        sheet = Image.new('RGB', (tile * 5, tile + 116), '#f0f1f3')
        draw = ImageDraw.Draw(sheet)
        draw.text((10, 10), f"{category}  {j['target_view']}  {j['defect_type']}  "
                  f"Evidence {j['evidence_level']}  {j['validation_status']}", fill='black')
        draw.text((10, 29), f"NG mask: {j['source_ng_mask']}", fill='black')
        draw.text((10, 48), f"Normal capture: {j['normal_capture_id']}    Job: {j['job_id']}", fill='black')
        draw.text((10, 67), 'Real mask placement preview. No Diffusion output.', fill='black')
        for i, (label, raster) in enumerate([
            ('Normal target', normal), ('Original NG mask', source.astype(np.uint8) * 255),
            ('Guidance mask', guide.astype(np.uint8) * 255), ('Overlay', overlay),
            ('Overlay crop', overlay[y0:y1, x0:x1]),
        ]):
            draw.text((tile * i + 8, 93), label, fill='black')
            sheet.paste(Image.fromarray(raster).resize((tile, tile)), (tile * i, 112))
        sheet.save(folder / f'{category}.jpg', quality=90)
    files = {category: f'{category}.jpg' for category in selected}
    from html import escape
    html = '<!doctype html><meta charset="utf-8"><title>R12 placement review</title>'
    html += '<h1>R12 mask placement review</h1><p>Actual Real-IAD inputs and guidance masks.</p><ul>'
    for category, filename in sorted(files.items()):
        html += f'<li><a href="{escape(filename)}">{escape(category)}</a></li>'
    atomic_text(folder / 'index.html', html + '</ul>')
    return sorted(files)


def report(out, dataset, jobs, records, split, rejects, args):
    def distribution(key):
        tally = Counter((j['category'], j[key]) for j in jobs)
        write_csv(out / f'{key}_distribution.csv',
                  [{'category': c, key: k, 'jobs': v} for (c, k), v in sorted(tally.items())])
        return dict(sorted(Counter(j[key] for j in jobs).items()))

    counts = counts_for(jobs)
    for key, name in (('source', 'source_mask_reuse'), ('capture', 'normal_capture_reuse'),
                      ('target', 'target_image_reuse')):
        paths = defaultdict(set)
        for job in jobs:
            if key == 'source':
                paths[job['source_ng_mask_sha256']].add(job['source_ng_mask'])
            elif key == 'capture':
                paths[job['normal_capture_id']].add(job['category'])
            else:
                paths[job['normal_image_hashes'][job['target_view']]].add(
                    job['normal_images'][job['target_view']])
        write_csv(out / f'{name}.csv', [
            {key: k, 'jobs': v, 'associated_paths_or_classes': encode(sorted(paths[k]))}
            for k, v in sorted(counts[key].items())])
    split_counts = dict(Counter(j['split_status'] for j in jobs))
    # Preparation checks do not approve generated RGB or finalize a dataset.
    training = {'manifest_sha256': split.sha256, 'provenance': split.provenance,
                'conservative_serial_conflicts': len(split.leaks) if split.sha256 else None,
                'work_status_counts': split_counts,
                'approved_training_jobs': 0, 'training_export': 'BLOCKED'}
    write_json(out / 'split_validation.json', training)
    write_csv(out / 'validation_failures.csv', rejects)
    write_csv(out / f'class_balance_{args.target_per_class}.csv', records)
    by_class = defaultdict(list)
    for j in jobs:
        by_class[j['category']].append(j)
    write_csv(out / 'class_diversity.csv', [
        {'category': category, 'jobs': len(group),
         'unique_source_mask_hashes': len({j['source_ng_mask_sha256'] for j in group}),
         'unique_capture_ids': len({j['normal_capture_id'] for j in group}),
         'unique_target_image_hashes': len({job_pair(j)[0] for j in group})}
        for category, group in sorted(by_class.items())])
    reviewed = contact_sheets(out, dataset, jobs)
    summary = {'jobs': len(jobs), 'target_per_class': args.target_per_class,
               'shortfall': sum(r['open_jobs'] for r in records),
               'classes_at_target': sum(r['open_jobs'] == 0 for r in records),
               'unique_source_mask_hashes': len(counts['source']),
               'unique_normal_captures': len(counts['capture']),
               'unique_target_image_hashes': len(counts['target']),
               'source_reuse_histogram': dict(Counter(counts['source'].values())),
               'capture_reuse_histogram': dict(Counter(counts['capture'].values())),
               'max_source_reuse_exceedances': sum(v > args.max_source_reuse
                                                    for v in counts['source'].values()),
               'max_normal_reuse_exceedances': sum(v > args.max_normal_reuse
                                                    for v in counts['capture'].values()),
               'max_target_reuse_exceedances': sum(v > args.max_target_reuse
                                                    for v in counts['target'].values()),
               'local_translation_jobs': sum(any(j.get('placement_offset', (0, 0))) for j in jobs),
               'defect_types': distribution('defect_type'), 'target_views': distribution('target_view'),
               'evidence': distribution('evidence_level'), 'origins': distribution('origin'),
               'split': training, 'contact_sheet_categories': reviewed, 'new_diffusion_calls': 0,
               'new_diffusion_images': 0}
    write_json(out / 'summary.json', summary)
    return summary


def execute(args):
    start = perf_counter()
    out = args.output
    research = args.research_root
    if args.command == 'audit':
        full_audit = True
    else:
        full_audit = False
    features_path = research / 'results/r10h_mask_analysis_v2/mask_features.csv'
    evidence_file = research / 'inputs/r12_fill_evidence.json'
    index, normals, features = index_dataset(args.dataset, features_path)
    evidence, classifier = evidence_classifier(evidence_file)
    index.update(hotspot_candidates=len(evidence['hotspots']), evidence_single_rows=len(evidence['single']),
                 features_sha256=file_sha(features_path), evidence_sha256=file_sha(evidence_file))
    errors_path = features_path.with_name('errors.csv')
    if errors_path.is_file():
        errors = rows(errors_path)
        index['r10_rejected_records'] = len(errors)
        index['r10_rejection_reasons'] = dict(Counter(r['error'] for r in errors))
    categories = sorted(set(args.categories or index['categories']))
    require(set(categories) <= set(index['categories']), 'UNKNOWN_CATEGORY')
    index_out = out / 'inventory.json'
    write_json(index_out, index)
    if args.command == 'inventory':
        write_jobs(out / 'normal_capture_index.jsonl',
                   ({'capture_id': key, 'images': paths} for key, paths in normals.items()))
        write_csv(out / 'ng_mask_index.csv', features)
        return {'inventory': len(normals), 'sources': len(features)}

    split = SplitIndex(args.split_manifest)
    validator = Validator(args.dataset, normals, split)
    normal_groups, sources = group_inventory(normals, features)
    checkpoint = out / 'job_manifest.jsonl'
    fill_checkpoint = out / 'fill_checkpoint.jsonl'
    if (checkpoint.exists() or fill_checkpoint.exists()) and not args.resume:
        raise ValueError('Existing work directory requires --resume')
    rejects = []
    archives = {}
    if checkpoint.exists() and args.command != 'audit':
        prior = read_jobs(checkpoint)
        if (args.command == 'plan' or args.dry_run) and reusable_validation(
                out / 'validate_execution.json', checkpoint, args.dataset, split):
            jobs = prior
        else:
            jobs, rejects = validate_batch(((j['job_id'], j) for j in prior), validator.validate)
    else:
        archive_path = out / 'archive_audit.json'
        if archive_path.exists() and not full_audit:
            archives = read_json(archive_path)
        jobs, audited = load_archives(research, out, validator, features, classifier, categories,
                                      full_audit=full_audit)
        archives.update(audited)
        write_json(archive_path, archives)
        rejects = [*archives['r12_d1_failures'], *archives['r12_d2_failures'],
                   *archives['r12_d2_copy_conflicts']]
    if fill_checkpoint.exists():
        archived_ids = {j['job_id'] for j in jobs}
        recovered, rejected = validate_batch(
            ((j['job_id'], j) for j in read_jobs(fill_checkpoint) if j['job_id'] not in archived_ids),
            validator.validate, already=jobs)
        jobs.extend(recovered)
        rejects.extend(rejected)
    if args.carry_manifest:
        known = {j['job_id'] for j in jobs}
        quantities = Counter(j['category'] for j in jobs)
        incoming = ((j['job_id'], j) for j in read_jobs(args.carry_manifest)
                    if j['job_id'] not in known and j['category'] in categories
                    and quantities[j['category']] < args.target_per_class)
        carried, rejected = validate_batch(incoming, validator.validate, already=jobs)
        reuse = counts_for(jobs)
        for job in carried:
            category = job['category']
            if quantities[category] >= args.target_per_class:
                continue
            keys = (('source', job['source_ng_mask_sha256'], args.max_source_reuse),
                    ('capture', job['normal_capture_id'], args.max_normal_reuse),
                    ('target', job_pair(job)[0], args.max_target_reuse))
            if any(reuse[k][v] >= cap for k, v, cap in keys):
                rejected.append({'job_id': job['job_id'], 'reason': 'CARRY_REUSE_CAP'})
                continue
            jobs.append(job)
            quantities[category] += 1
            for label, value, _ in keys:
                reuse[label][value] += 1
        rejects.extend(rejected)
        if not args.dry_run and args.command != 'plan':
            write_csv(out / 'carry_import_exclusions.csv', rejected)

    scoped_jobs = [j for j in jobs if j['category'] in categories]
    records = plan(scoped_jobs, categories, normal_groups, sources, args)
    if args.command == 'plan' or args.dry_run:
        write_csv(out / f'plan_{args.target_per_class}.csv', records)
        return {'validated': len(scoped_jobs), 'open_jobs': sum(r['open_jobs'] for r in records),
                'capacity_shortfall_min': sum(r['capacity_shortfall_min'] for r in records),
                'elapsed_seconds': round(perf_counter() - start, 2)}

    if args.command in {'augment', 'balance', 'fill', 'run'}:
        if args.command == 'augment':
            require(args.max_augmentations > 0, 'AUGMENTATION_DISABLED')
        fill_report_path = out / 'fill_attempts.json'
        fill_reports = read_json(fill_report_path) if fill_report_path.exists() else {}
        policy = {k: v for k, v in vars(args).items()
                  if k.startswith('max_') or k in {'seed', 'target_per_class'}}
        signature = stable_key(policy, categories, str(args.dataset), index['features_sha256'],
                               index['evidence_sha256'], split.sha256)
        failed_path = out / f'fill_rejections_{signature[:16]}.json'
        failed_sources = set(read_json(failed_path)) if failed_path.exists() else set()

        def remember_failure(key):
            failed_sources.add(key)
            write_json(failed_path, sorted(failed_sources))

        new_dir = out / 'masks'
        new_dir.mkdir(exist_ok=True)
        produced = [job for job in jobs if job['origin'] == 'R12-INTEGRATED']

        def accept(job, mask):
            dest = new_dir / f"{job['job_id']}.png"
            save_mask(dest, mask)
            prepared = {**job, 'guidance_mask': str(dest), 'guidance_mask_sha256': file_sha(dest)}
            produced.append(prepared)
            jobs.append(prepared)
            write_jobs(fill_checkpoint, produced)

        for category in categories:
            validator.foreground_bits.cache_clear()
            attempts = fill_category(
                category, jobs, normal_groups[category], sources[category], classifier,
                validator, args, accept, failed_sources=failed_sources,
                remember_failure=remember_failure)
            if attempts or category not in fill_reports:
                fill_reports[category] = dict(attempts)
        write_json(fill_report_path, fill_reports)

    if args.command in {'audit', 'validate'}:
        # These modes publish counts and evidence but leave the job checkpoint alone.
        write_csv(out / 'validation_failures.csv', rejects)
        summary = {'valid_jobs': len(scoped_jobs), 'rejected_records': len(rejects)}
    else:
        materialize_guidance(out, jobs)
        write_jobs(checkpoint, jobs)
        if fill_checkpoint.exists():
            write_jobs(fill_checkpoint, (j for j in jobs if j['origin'] == 'R12-INTEGRATED'))
        scoped_jobs = [j for j in jobs if j['category'] in categories]
        records = plan(scoped_jobs, categories, normal_groups, sources, args)
        summary = report(out, args.dataset, scoped_jobs, records, split, rejects, args)
    if checkpoint.is_file():
        summary.update(manifest_sha256=file_sha(checkpoint), dataset_root=str(args.dataset),
                       split_sha256=split.sha256)
    summary['elapsed_seconds'] = round(perf_counter() - start, 2)
    write_json(out / f'{args.command}_execution.json', summary)
    return summary


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('audit', 'inventory', 'plan', 'augment', 'balance',
                                            'fill', 'validate', 'export', 'report', 'run'))
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--research-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--categories', nargs='+')
    parser.add_argument('--split-manifest', type=Path)
    parser.add_argument('--carry-manifest', type=Path,
                        help='Revalidate prepared jobs from a separate output and use remaining quota')
    parser.add_argument('--target-per-class', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-source-reuse', type=int, default=3)
    parser.add_argument('--max-normal-reuse', type=int, default=1)
    parser.add_argument('--max-target-reuse', type=int, default=1)
    parser.add_argument('--max-attempts', type=int, default=30)
    parser.add_argument('--max-augmentations', type=int, choices=range(7), default=6)
    parser.add_argument('--max-placement-offset', type=int, default=MAX_PLACEMENT_OFFSET)
    parser.add_argument('--max-type-fraction', type=float, default=1.0)
    parser.add_argument('--max-view-fraction', type=float, default=1.0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    for key in ('dataset', 'research_root', 'output'):
        setattr(args, key, getattr(args, key).resolve())
    if min(args.target_per_class, args.max_source_reuse, args.max_normal_reuse,
           args.max_target_reuse, args.max_attempts) < 1:
        parser.error('Targets, reuse caps and attempt cap must be positive')
    if not (0 < args.max_type_fraction <= 1 and 0 < args.max_view_fraction <= 1):
        parser.error('Concentration fractions must be in (0, 1]')
    if not 0 <= args.max_placement_offset <= MAX_PLACEMENT_OFFSET:
        parser.error('Placement offset exceeds the supported local search radius')
    if any(root in (args.output, *args.output.parents) for root in
           (args.dataset, args.research_root)):
        parser.error('Output must be outside the dataset and the archived research directory')
    return args


def main():
    args = parse()
    cv2.setNumThreads(2)
    with experiment_lock(args.output):
        started = perf_counter()
        result = execute(args)
        target = args.target_per_class
        write_json(args.output / f'{args.command}_{target}_receipt.json', {
            'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            'elapsed_seconds': round(perf_counter() - started, 2),
            'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'result': result,
        })
        print(encode(result))


if __name__ == '__main__':
    main()
