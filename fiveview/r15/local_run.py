"""Single-PC production using the R13 editor and durable result store."""
from collections import Counter
from datetime import datetime, timedelta, timezone
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import re
import statistics
from threading import Lock
from types import SimpleNamespace

from ..r12 import stable_key
from ..r12_validation import CONFIG, require
from ..r13.__main__ import Events, process_job
from ..r13.engine import Editor, configure_runtime, generation_identity, monitor, resource_sample
from ..r13.jobs import ordered_jobs, prepare
from ..r13.store import Store, audit_folder, durable_json, raster, read_json
from ..roi import file_sha
from .local_candidates import (ERRORS, TARGET, input_pin, load_candidates, prepare_candidates,
                               product_key, validated, workspace_inventory)

LEGACY_CODE = {
    'f0cdfc4e272f332ee39960038986855dc337f14dca1e20c31eb015cdaf358155',
    '1d36bcb004ec33317bf1c3a77aab4fee95e8cf7604d6b0e4e18c1787cbf9b82e',
}
HEX = re.compile(r'[a-f0-9]{64}')
MACHINE_LOCK = Path('/tmp') / f'uns-anomaly-r13-{os.getuid()}.lock'


def busy(path):
    try:
        with path.open('rb') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True


def contract(config, model):
    return {'worker_id': config.worker, 'categories': config.categories,
            'target_per_category': getattr(config, 'target', TARGET),
            'model': model, 'execution': config.execution, 'prompts': config.policy,
            'r12_inputs_sha256': input_pin(config.bundle),
            'split_sha256': file_sha(config.split) if config.split else None}


def pin_run(config, model):
    current = contract(config, model)
    path = config.output / 'run_manifest.json'
    if path.exists():
        require(read_json(path) == current, 'Run contract changed; restore original settings or use a new output')
    else:
        durable_json(path, current)
    return current


def verify_identity(identity, job, run, origin):
    model = identity['model']
    known = run['model']
    code = model['code_fingerprint']
    require(HEX.fullmatch(code) and HEX.fullmatch(known['code_fingerprint'])
            and known['weights_fingerprint'] == stable_key(known['component_hashes'])
            and {k: v for k, v in model.items() if k != 'code_fingerprint'}
            == {k: v for k, v in known.items() if k != 'code_fingerprint'},
            'Model weights or provenance mismatch')
    require(origin in ('new', 'reused') and
            (code == known['code_fingerprint'] or origin == 'reused' and code in LEGACY_CODE),
            'Unrecognized generation code fingerprint')
    settings = run['execution']
    require(settings['storage'] == 'reference' and settings['change_threshold'] == 2
            and settings['restore_attention'] is True and 1 <= settings['threads'] <= 4,
            'Unsupported CPU generation settings')
    if origin == 'reused':
        require(type(identity['threads']) is int and 1 <= identity['threads'] <= 4,
                'Legacy CPU thread policy mismatch')
        settings = {**settings, 'threads': identity['threads']}
    expected = generation_identity(job, model, run['prompts'], settings, None)
    require(identity == expected and identity['schedule'] == CONFIG,
            'Generation ID, schedule, prompt or execution policy mismatch')


def comparable(job):
    return {k: v for k, v in job.items() if k not in (
        'guidance_mask', 'placement_base', 'placement_base_sha256', 'placement_anchor',
        'source_ng_image_sha256', 'split_status')}


def verify_result(folder, candidate, root, validator, run, origin, *, transport=False):
    require(candidate['category'] in run['categories'], 'Result outside worker assignment')
    candidate = validated(candidate, root, validator)
    result = read_json(folder / 'result.json')
    job = result['input']
    require(comparable(job) == comparable(candidate), 'Result input differs from validated candidate')
    if origin == 'new':
        mask_locations = {'guidance_mask', 'placement_base'}
        require(result['worker_id'] == run['worker_id']
                and {k: v for k, v in job.items() if k not in mask_locations}
                == {k: v for k, v in candidate.items() if k not in mask_locations},
                'Worker ID or candidate metadata mismatch')
    identity = result['identity']
    verify_identity(identity, job, run, origin)
    require(folder.name == identity['generation_id'], 'Result directory differs from generation ID')
    # Candidate validation verified portable mask and original JPEGs. R13 still requires
    # the untouched original input dictionary when checking the stored result identity.
    prepared = prepare(candidate, validator.dataset, root)
    audit_folder(folder, job, prepared, identity, result, transport=transport)
    duration = result['execution_seconds']
    require(type(duration) in (int, float) and 0 <= duration < 86400, 'Invalid execution duration')
    return result, sha256(raster(folder / 'generated.png').tobytes()).hexdigest()


def entries(output):
    folder = output / 'plan'
    records = {}
    for path in sorted(folder.glob('*.json')):
        row = read_json(path)
        require(re.fullmatch('[0-9a-f]{24}', path.stem) and path.stem == row['job_id']
                and re.fullmatch('[0-9a-f]{32}', row['identity']['generation_id']),
                f'Invalid production checkpoint: {path}')
        records[path.stem] = row
    return records


def save_entry(output, row):
    path = output / 'plan' / f"{row['job_id']}.json"
    path.parent.mkdir(exist_ok=True)
    durable_json(path, row)


def result_dir(output, entry):
    return output / ('reused' if entry['origin'] == 'reused' else 'jobs') / entry['identity']['generation_id']


def exhausted(state):
    return state['status'] == 'FAILED_PERMANENT' or (
        state['status'] in ('FAILED_RETRYABLE', 'INTERRUPTED', 'RUNNING')
        and state['attempts'] - state.get('budget_start', 0) >= 2)


def audit_run(config, run, validator, *, jobs=None, progress=None):
    jobs = load_candidates(config) if jobs is None else jobs
    by_id = {job['job_id']: job for job in jobs}
    accepted, errors, uniqueness = {}, [], set()
    for jid, entry in entries(config.output).items():
        path = result_dir(config.output, entry)
        state = config.output / 'state' / f'{path.name}.json'
        claimed = state.exists() and read_json(state)['status'] == 'SUCCEEDED'
        if not claimed and not path.exists():
            continue
        try:
            job = by_id[jid]
            if entry['origin'] == 'reused':
                require(file_sha(path / 'result.json') == entry['reused_result_sha256'],
                        'Legacy result metadata differs from the audited import')
            result, pixels = verify_result(path, job, config.output, validator, run, entry['origin'])
            require(result['identity'] == entry['identity'], 'Result differs from checkpoint')
            keys = {('product', product_key(job)), ('pixels', pixels), ('generation', path.name)}
            require(uniqueness.isdisjoint(keys), 'Duplicate product, pixels or generation ID')
            uniqueness.update(keys)
            accepted[jid] = {'job': job, 'entry': entry, 'result': result, 'pixel_sha256': pixels}
        except ERRORS as exc:
            errors.append({'job_id': jid, 'generation_id': path.name, 'reason': str(exc)})
        if progress:
            progress()
    counts = Counter(row['job']['category'] for row in accepted.values())
    receipt = {'passed': len(accepted), 'failed': errors, 'new': sum(
        row['entry']['origin'] == 'new' for row in accepted.values()),
        'reused': sum(row['entry']['origin'] == 'reused' for row in accepted.values()),
        'counts': {item: counts[item] for item in config.categories}, 'target_per_category': run['target_per_category']}
    return accepted, receipt


def import_legacy(config, run, data, archive):
    """Read an R14/R15 results directory without opening its operational database."""
    from .local_candidates import copy_checked, portable_masks, publish_directory
    from ..r12 import read_jobs, write_jobs

    output = config.output
    baseline = {job['job_id']: job for job in read_jobs(config.bundle / 'baseline.jsonl')
                if job['category'] in config.categories}
    current = {job['job_id']: job for job in load_candidates(config)}
    planned = entries(output)
    accepted, existing_imports, excluded = [], [], []
    reserved = {product_key(job) for job in current.values()}
    hashes = set()
    for existing in planned.values():
        path = result_dir(output, existing) / 'generated.png'
        if path.exists():
            hashes.add(sha256(raster(path).tobytes()).hexdigest())
    (output / 'reused').mkdir(exist_ok=True)
    folders = sorted(archive.iterdir())
    require(bool(folders), f'No legacy results in {archive}')
    for folder in folders:
        try:
            result = read_json(folder / 'result.json')
            if result['input']['category'] not in config.categories:
                continue
            jid = result['job_id']
            require(jid in baseline, f'No R12 candidate provenance for Job ID {jid}')
            job = baseline[jid]
            prior = planned.get(jid)
            if prior and prior['origin'] == 'reused':
                require(file_sha(folder / 'result.json') == prior['reused_result_sha256'],
                        'Archive differs from existing legacy import')
                verify_result(result_dir(output, prior), current[jid], output, data.validator, run, 'reused')
                existing_imports.append(prior['identity']['generation_id'])
                continue
            require(jid not in planned, 'Job already registered')
            require(jid in current or product_key(job) not in reserved, 'Normal product already reserved')
            job = validated(job, config.bundle, data.validator)
            result, pixels = verify_result(folder, job, config.bundle, data.validator, run, 'reused')
            require(pixels not in hashes, 'Duplicate generated pixels')
            require(result['quality_status'] != 'QUALITY_REJECTED', 'Existing result failed visual review')
            if jid in current:
                require(current[jid] == job, 'Candidate differs from workspace manifest')
            job = portable_masks(job, config.bundle, output)
            entry = {'job_id': jid, 'origin': 'reused', 'identity': result['identity'],
                     'reused_result_sha256': file_sha(folder / 'result.json')}
            dest = result_dir(output, entry)
            if not dest.exists():
                with publish_directory(dest) as stage:
                    for name, digest in (result['files'] | {'result.json': entry['reused_result_sha256']}).items():
                        copy_checked(folder / name, stage / name, digest)
            verify_result(dest, job, output, data.validator, run, 'reused')
            require(file_sha(dest / 'result.json') == entry['reused_result_sha256'],
                    'Copied legacy metadata differs from archive')
            checkpoint = output / 'candidate-state'
            checkpoint.mkdir(exist_ok=True)
            durable_json(checkpoint / f'{jid}.json', job)
            current[jid] = job
            write_jobs(output / 'job_manifest.jsonl', current.values())
            save_entry(output, entry)
            planned[jid] = entry
            hashes.add(pixels)
            reserved.add(product_key(job))
            accepted.append(result['generation_id'])
        except ERRORS as exc:
            excluded.append({'generation_id': folder.name, 'reason': str(exc)})
    receipt = {'imported': accepted, 'already_imported': existing_imports, 'excluded': excluded}
    durable_json(output / 'legacy_receipt.json', receipt)
    return receipt


def checkpoint_status(config):
    output = config.output
    jobs = load_candidates(config)
    planned = entries(output)
    candidates = Counter(j['category'] for j in jobs)
    counts = {item: Counter(candidates=candidates[item]) for item in config.categories}
    for job in jobs:
        entry = planned.get(job['job_id'])
        group = counts[job['category']]
        if entry is None:
            group['unassigned'] += 1
            continue
        path = result_dir(output, entry)
        state = output / 'state' / f'{path.name}.json'
        status = read_json(state)['status'] if state.exists() else 'PENDING'
        if (status == 'SUCCEEDED' or entry['origin'] == 'reused') and (path / 'result.json').is_file():
            group['completed'] += 1
            group[entry['origin']] += 1
        elif state.exists() and exhausted(read_json(state)):
            group['failed'] += 1
        else:
            group['scheduled'] += 1
        group['replacements'] += bool(entry.get('replaces'))
    fields = ('candidates', 'completed', 'new', 'reused', 'unassigned', 'scheduled', 'failed', 'replacements',
              'candidate_shortfall', 'remaining')
    target = getattr(config, 'target', TARGET)
    for group in counts.values():
        group.update({field: 0 for field in fields})
        group['target'] = target
        group['remaining'] = max(0, target - group['completed'])
        group['candidate_shortfall'] = max(0, target - group['candidates'] + group['failed'])
        group['pending'] = min(group['remaining'], group['unassigned'] + group['scheduled'])
        group['progress'] = group['completed'] / target
    totals = {key: sum(group[key] for group in counts.values()) for key in (*fields, 'target', 'pending')}
    live_file = output / 'progress.json'
    live = read_json(live_file) if live_file.exists() else {}
    active = busy(output / '.lock')
    live_job = live.get('job_id')
    current = planned.get(live_job) if active else None
    if current:
        state_path = output / 'state' / f"{current['identity']['generation_id']}.json"
        if not state_path.exists() or read_json(state_path)['status'] != 'RUNNING':
            current = None
    durations = live.get('recent_generation_seconds', [])
    average = statistics.mean(durations) if durations else None
    eta_seconds = round((totals['target'] - totals['completed']) * average) if average else None
    return {'worker_id': config.worker, 'active': active, 'paused': (output / 'PAUSE').exists(),
            'categories': counts, 'totals': totals, 'progress': totals['completed'] / totals['target'],
            'model_loads': live.get('model_loads', 0), 'current_job_id': live_job if current else None,
            'current_category': live.get('category') if current else None,
            'mean_generation_seconds': average, 'products_per_hour': 3600 / average if average else None,
            'eta_seconds': eta_seconds,
            'estimated_finish_utc': (datetime.now(timezone.utc) + timedelta(seconds=eta_seconds)).isoformat()
            if eta_seconds is not None else None,
            'resources': live.get('resources') if active else resource_sample(output),
            'last_worker_resources': live.get('resources'), 'audit': str(output / 'audit.json')}


def produce(config, run, data, stop, *, limit=None, categories=None, use_prepared=False, editor_factory=Editor):
    output = config.output
    planned = entries(output)
    categories = config.categories if categories is None else categories
    quota = run['target_per_category']
    if use_prepared:
        jobs = load_candidates(config)
        require(bool(jobs) and len({product_key(j) for j in jobs}) == len(jobs),
                'Expected a nonempty candidate manifest with unique normal products')
        require(len({j['job_id'] for j in jobs}) == len(jobs), 'Duplicate prepared Job ID')
    else:
        jobs, _ = prepare_candidates(config, data, dict.fromkeys(categories, quota),
                                     preferred=planned, stop=stop)
    store = Store(output)
    accepted, receipt = audit_run(config, run, data.validator, jobs=jobs)
    for issue in receipt['failed']:
        entry = planned[issue['job_id']]
        store.isolate(result_dir(output, entry))
        state = store.state(issue['generation_id'])
        store.update(issue['generation_id'], 'FAILED_PERMANENT', state['attempts'], reason=issue['reason'])
    existing = {j['job_id'] for j in jobs}
    require(all(key in existing for key in accepted), 'Completed job missing from candidate manifest')
    counts = Counter(row['job']['category'] for row in accepted.values())
    pixels_seen = {row['pixel_sha256'] for row in accepted.values()}
    failed = {entry['job_id'] for entry in planned.values()
              if exhausted(store.state(entry['identity']['generation_id']))}
    live_path = output / 'progress.json'
    previous = read_json(live_path) if live_path.exists() else {}
    durations = previous.get('recent_generation_seconds', [])[-20:]
    live = {'job_id': None, 'category': None, 'recent_generation_seconds': durations,
            'model_loads': 0, 'resources': resource_sample(output)}
    log = Events(output, config.worker)
    live_lock = Lock()
    attempts = 0

    def event(kind, **fields):
        nonlocal attempts
        log(kind, **fields)
        with live_lock:
            if kind == 'JOB_BEGIN':
                attempts += 1
            if kind == 'MODEL_LOADED':
                live['model_loads'] = fields['load_count']
            if kind == 'SUCCEEDED':
                durations.append(fields['seconds'])
                del durations[:-20]
            if kind in ('RESOURCE', 'RUN_START', 'JOB_BEGIN', 'SUCCEEDED', 'RUN_END', 'MODEL_LOADED'):
                live['resources'] = resource_sample(output)
                durable_json(live_path, live)

    def blocked():
        from .__main__ import blockers
        if stop():
            return 'PAUSED'
        if limit is not None and attempts >= limit:
            return 'LIMIT_REACHED'
        if editor.editor is None and blockers(resource_sample(output), config.execution):
            return 'RESOURCE_BLOCKED'
        return None

    configure_runtime(config.execution['threads'])
    editor = editor_factory(config.model, config.execution, event)
    args = SimpleNamespace(dataset=config.dataset, output=output, manifest=output / 'job_manifest.jsonl',
                           max_retries=1, worker_id=config.worker, before_attempt=blocked)
    event('RUN_START')
    try:
        with monitor(output, config.execution['resource_interval'], event):
            for item in categories:
                while counts[item] < quota and not blocked():
                    available = [j for j in jobs if j['category'] == item
                                 and j['job_id'] not in accepted and j['job_id'] not in failed]
                    if not available:
                        target = sum(j['category'] == item for j in jobs) + quota - counts[item]
                        jobs, _ = prepare_candidates(config, data, {item: target}, preferred=planned, stop=stop)
                        added = [j for j in jobs if j['category'] == item and j['job_id'] not in planned]
                        if not added:
                            break
                        available = added
                    ranked = ordered_jobs(available, 42)[item]
                    # First recover an interrupted assignment, then use R13 ranking.
                    available = sorted(ranked, key=lambda job: job['job_id'] not in planned)
                    for job in available:
                        if counts[item] >= quota or blocked():
                            break
                        jid = job['job_id']
                        entry = planned.get(jid)
                        if entry is None:
                            replaced = {e.get('replaces') for e in planned.values()}
                            prior_failed = next((j['job_id'] for j in jobs if j['category'] == item
                                                 and j['job_id'] in failed and j['job_id'] not in replaced), None)
                            identity = generation_identity(job, run['model'], run['prompts'], run['execution'], None)
                            entry = {'job_id': jid, 'identity': identity, 'origin': 'new', 'replaces': prior_failed}
                            save_entry(output, entry)
                            planned[jid] = entry
                            if prior_failed:
                                event('REPLACEMENT', job_id=jid, replaces=prior_failed)
                        if entry['origin'] == 'reused':
                            failed.add(jid)
                            continue
                        verify_identity(entry['identity'], job, run, 'new')
                        if use_prepared:
                            try:
                                require(validated(job, output, data.validator) == job,
                                        'Prepared candidate changed since validation')
                            except ERRORS as exc:
                                gid = entry['identity']['generation_id']
                                store.update(gid, 'FAILED_PERMANENT', store.state(gid)['attempts'], reason=str(exc))
                                event('FAILED_PERMANENT', job_id=jid, reason=str(exc))
                                failed.add(jid)
                                continue
                        with live_lock:
                            live.update(job_id=jid, category=item)
                        outcome = process_job(store, entry, job, args, editor, event, config.execution)
                        if outcome in ('RESOURCE_BLOCKED', 'PAUSED', 'LIMIT_REACHED'):
                            return finish(config, run, data, jobs, event, outcome)
                        if outcome == 'SUCCEEDED':
                            path = result_dir(output, entry)
                            pixels = sha256(raster(path / 'generated.png').tobytes()).hexdigest()
                            if pixels not in pixels_seen:
                                pixels_seen.add(pixels)
                                counts[item] += 1
                                accepted[jid] = True
                                continue
                            store.isolate(path)
                            gid = entry['identity']['generation_id']
                            store.update(gid, 'FAILED_PERMANENT', store.state(gid)['attempts'],
                                         reason='Duplicate generated pixels')
                            event('FAILED_PERMANENT', job_id=jid, reason='Duplicate generated pixels')
                        failed.add(jid)
    finally:
        editor.close()
    reason = 'COMPLETE' if all(counts[item] == quota for item in categories) else (
        blocked() or 'CANDIDATE_EXHAUSTED')
    return finish(config, run, data, jobs, event, reason)


def finish(config, run, data, jobs, event, reason):
    _, receipt = audit_run(config, run, data.validator, jobs=jobs)
    receipt['stop_reason'] = reason
    durable_json(config.output / 'audit.json', receipt)
    event('RUN_END', successes=receipt['passed'])
    return receipt
