"""Run, verify and benchmark CPU-only AnomalyAny jobs from an R12 manifest."""
import argparse
from collections import Counter
from html import escape
import json
import os
from pathlib import Path
import signal
import statistics
import sys
from threading import Lock
from time import perf_counter
import tomllib
from uuid import uuid4

from .engine import (Editor, InferenceFault, configure_runtime, footprint, monitor, prompts_for,
                     resource_allowed, resource_sample)
from .jobs import load_manifest, prepare, select
from .store import Store, audit_folder, durable_json, machine_lock, now, read_json, write_stage
from ..r12 import atomic_text, encode, stable_key, write_csv
from ..r12_validation import CONFIG, require
from ..roi import file_sha

ROOT = Path(__file__).resolve().parents[2]
TERMINAL = {'FAILED_PERMANENT', 'FAILED_RETRYABLE', 'INTERRUPTED'}


class Events:
    def __init__(self, output, worker, pause=None):
        self.path = output / 'events.jsonl'
        self.worker = worker
        self.pause = pause
        self.session = uuid4().hex
        self.lock = Lock()

    def __call__(self, event, **fields):
        with self.lock, self.path.open('a') as stream:
            stream.write(encode({'event': event, 'at': now(), 'worker_id': self.worker,
                                 'session': self.session, **fields}) + '\n')
            stream.flush()
        if event not in ('RESOURCE', 'JOB_BEGIN', 'DIFFUSION_END'):
            print(event, fields.get('job_id', ''), fields.get('reason', ''), flush=True)
        if self.pause == event:
            # Experimental checkpoints only. SIGSTOP leaves the real on-disk state intact.
            os.kill(os.getpid(), signal.SIGSTOP)


def generation_identity(job, model, policy, execution, seed):
    identity = {'model': model, 'schedule': CONFIG, 'prompt': prompts_for(policy, job),
                'seed': job['seed'] if seed is None else seed, 'storage': execution['storage'],
                'threads': execution['threads'], 'threshold': execution['change_threshold'],
                'restore_attention': execution['restore_attention']}
    # Content identity excludes absolute file paths but includes the full R12 dependency hashes.
    key = stable_key('r13.generation.v1', job['job_id'], job['normal_image_hashes'],
                     job['source_ng_mask_sha256'], job['guidance_mask_sha256'], job['crop'],
                     identity)
    return {**identity, 'generation_id': key[:32]}


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('diagnose', 'validate', 'plan', 'run', 'benchmark', 'audit', 'stats'))
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/r13-worker.toml')
    parser.add_argument('--prompts', type=Path, default=ROOT / 'configs/r13-prompts.toml')
    parser.add_argument('--worker-id', default=os.uname().nodename)
    parser.add_argument('--threads', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--selection-seed', type=int, default=42)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--per-class', type=int)
    parser.add_argument('--categories', nargs='+')
    parser.add_argument('--job-id', action='append')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--max-retries', type=int, default=1)
    parser.add_argument('--max-replacements', type=int, default=12)
    parser.add_argument('--storage', choices=('copy', 'reference'))
    parser.add_argument('--change-threshold', type=int)
    parser.add_argument('--reload-each-job', action='store_true')
    parser.add_argument('--keep-attention', action='store_true')
    parser.add_argument('--no-heap-trim', action='store_true')
    parser.add_argument('--pause-at', choices=('BETWEEN_JOBS', 'SAVING', 'PUBLISHED'))
    parser.add_argument('--yield-after', type=int,
                        help='Process at most this many additional jobs from the frozen plan')
    args = parser.parse_args(argv)
    if args.command not in ('diagnose', 'stats') and (not args.dataset or not args.manifest):
        parser.error('--manifest and --dataset are required')
    if args.command in ('run', 'benchmark') and not (args.job_id or args.limit or args.per_class):
        parser.error('Explicitly scope generation with --job-id, --limit or --per-class')
    if args.max_retries < 0 or args.max_replacements < 0 or any(
            val is not None and val <= 0 for val in (args.threads, args.per_class, args.limit, args.yield_after)):
        parser.error('Invalid task, attempt or thread limits')
    if args.seed is not None and not 0 <= args.seed < 2**63:
        parser.error('Seed must fit in [0, 2**63)')
    for name in ('output', 'manifest', 'dataset'):
        path = getattr(args, name)
        if path:
            setattr(args, name, path.resolve())
    if args.dataset and args.dataset in (args.output, *args.output.parents):
        parser.error('Output must be outside dataset')
    if args.manifest and args.manifest.parent in (args.output, *args.output.parents):
        parser.error('Output must be separate from the R12 manifest directory')
    return args


def settings(args):
    config = tomllib.loads(args.config.read_text())
    model, execution = config['model'], config['execution']
    for key in ('source', 'weights', 'clip_weights'):
        model[key] = Path(model[key]).expanduser().resolve()
    for key in ('threads', 'storage', 'change_threshold'):
        if (value := getattr(args, key)) is not None:
            execution[key] = value
    execution['reload_each_job'] |= args.reload_each_job
    execution['restore_attention'] &= not args.keep_attention
    if args.no_heap_trim:
        execution['trim_heap'] = False
    require(execution['threads'] > 0 and 1 <= execution['change_threshold'] <= 255
            and execution['resource_interval'] > 0 and execution['storage'] in ('copy', 'reference')
            and execution['min_available_mib'] >= 0 and execution['min_disk_mib'] >= 0,
            'Invalid execution config')
    return model, execution


def candidates(jobs, args):
    subset = [j for j in jobs if not args.categories or j['category'] in args.categories]
    if args.job_id:
        by_id = {j['job_id']: j for j in subset}
        require(set(args.job_id) <= by_id.keys() and len(args.job_id) == len(set(args.job_id)),
                'Job IDs must exist and be unique')
        return [by_id[j] for j in args.job_id]
    require(bool(subset) and (not args.categories or {j['category'] for j in subset} == set(args.categories)),
            'Unknown or empty category selection')
    return subset


def selected_plan(jobs, args):
    pool = candidates(jobs, args)
    if args.job_id:
        planned = pool
    else:
        planned = select(pool, args.selection_seed, args.per_class)
    return planned[:args.limit], pool


def plan_store(args, jobs, model, policy, execution):
    folder = args.output / 'plans'
    folder.mkdir(exist_ok=True)
    latest = args.output / 'run_manifest.json'
    signature = {'input_sha256': file_sha(args.manifest), 'dataset': str(args.dataset),
                 'model': model, 'execution': execution, 'policy': policy, 'seed': args.seed,
                 'selection_seed': args.selection_seed, 'categories': args.categories,
                 'explicit_jobs': args.job_id, 'per_class': args.per_class, 'limit': args.limit,
                 'max_replacements': args.max_replacements}
    key = stable_key(signature)[:24]
    path = folder / f'{key}.json'
    if path.exists():
        require(args.resume, 'Use --resume for an existing plan')
        plan = read_json(path)
        require(plan['signature'] == signature, 'Frozen run signature changed')
    else:
        require(not args.resume, 'No matching frozen plan to resume')
        selected, pool = selected_plan(jobs, args)
        require(len(selected) > 0, 'No planned jobs')
        if args.per_class and args.limit is None and not args.job_id:
            require(set(Counter(j['category'] for j in selected).values()) == {args.per_class},
                    'Insufficient jobs for per-class target')
        identities = [generation_identity(j, model, policy, execution, args.seed) for j in selected]
        require(len({i['generation_id'] for i in identities}) == len(identities), 'Duplicate generation ID')
        plan = {'schema_version': 'r13.run.v1', 'signature': signature, 'plan_id': key,
                'created_at': now(), 'candidate_job_ids': [j['job_id'] for j in pool],
                'initial': [{'job_id': j['job_id'], 'identity': i} for j, i in zip(selected, identities)],
                'replacements': []}
        durable_json(path, plan)
    durable_json(latest, plan)
    return plan, path


def process_job(store, row, job, args, editor, event, execution):
    identity = row['identity']
    gid = identity['generation_id']
    state = store.state(gid)
    attempts = state['attempts']
    budget_start = state.get('budget_start', 0)
    emit = lambda kind, **fields: event(kind, generation_id=gid, job_id=job['job_id'], **fields)
    started = perf_counter()
    timings = {}
    try:
        prepared = prepare(job, args.dataset, args.manifest.parent)
    except (ValueError, OSError) as exc:
        store.update(gid, 'FAILED_PERMANENT', attempts, budget_start=budget_start, reason=str(exc))
        emit('FAILED_PERMANENT', reason=str(exc), stage='input', attempt=attempts)
        return 'FAILED_PERMANENT'
    timings['preprocess'] = perf_counter() - started
    final = store.final / gid
    stage_path = store.staging / gid
    if final.exists():
        try:
            result = audit_folder(final, job, prepared, identity)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            store.isolate(final)
            emit('QUARANTINED', reason=str(exc))
            # A corrupted committed artifact gets one fresh recovery budget.
            if state['status'] == 'SUCCEEDED':
                budget_start = attempts
        else:
            store.update(gid, 'SUCCEEDED', max(attempts, result['attempt']),
                         budget_start=budget_start, recovered=True)
            emit('REUSED', attempt=result['attempt'])
            return 'SUCCEEDED'
    if stage_path.exists():
        store.isolate(stage_path)
        emit('STAGING_QUARANTINED')
    if state['status'] == 'RUNNING':
        store.update(gid, 'INTERRUPTED', attempts, budget_start=budget_start)
        emit('INTERRUPTED', attempt=attempts)
    elif state['status'] == 'FAILED_PERMANENT':
        return 'FAILED_PERMANENT'
    elif state['status'] == 'SUCCEEDED' and not final.exists():
        budget_start = attempts
        emit('MISSING_COMMITTED_OUTPUT')
    while attempts - budget_start < 1 + args.max_retries:
        sample = resource_sample(args.output)
        if not resource_allowed(sample, execution):
            emit('RESOURCE_BLOCKED', **sample)
            return 'RESOURCE_BLOCKED'
        attempts += 1
        wall_start = perf_counter()
        cpu_start = sample['cpu_seconds']
        began = now()
        store.update(gid, 'RUNNING', attempts, budget_start=budget_start, worker_id=args.worker_id)
        emit('JOB_BEGIN', attempt=attempts, **sample)
        phase = 'inference'
        try:
            edited, token = editor.edit(prepared, job, identity, emit, timings)
            phase = 'result'
            details = {'worker_id': args.worker_id, 'attempt': attempts, 'started_at': began,
                       'timings': timings, 'token_index': token, 'resources_before': sample}
            stage, result = write_stage(store, identity, job, prepared, edited, details, emit)
            result['execution_seconds'] = perf_counter() - wall_start + timings['preprocess']
            result['resources_after'] = resource_sample(args.output)
            result['cpu_seconds'] = result['resources_after']['cpu_seconds'] - cpu_start
            durable_json(stage / 'result.json', result)
            store.publish(stage, gid)
        except (ValueError, OSError, RuntimeError, MemoryError, FloatingPointError) as exc:
            store.isolate(stage_path)
            engine_fault = isinstance(exc, InferenceFault) or (phase == 'inference' and isinstance(exc, RuntimeError))
            retry = engine_fault or isinstance(exc, OSError)
            if engine_fault:
                editor.close()
            status = 'FAILED_RETRYABLE' if retry else 'FAILED_PERMANENT'
            store.update(gid, status, attempts, budget_start=budget_start, reason=str(exc))
            emit(status, reason=str(exc), stage=phase, attempt=attempts)
            if retry:
                continue
            return status
        emit('PUBLISHED', attempt=attempts)
        store.update(gid, 'SUCCEEDED', attempts, budget_start=budget_start)
        emit('SUCCEEDED', attempt=attempts, seconds=result['execution_seconds'], **result['resources_after'])
        emit('BETWEEN_JOBS')
        return 'SUCCEEDED'
    emit('RETRY_LIMIT', attempt=attempts)
    return 'FAILED_RETRYABLE'


def reporting(args, plan, store, by_id=None, *, strict=False):
    out = args.output
    reports = out / 'reports'
    reports.mkdir(exist_ok=True)
    rows, issues = [], []
    states = Counter()
    good_by_class = Counter()
    known = {r['identity']['generation_id'] for r in plan['initial'] + plan['replacements']}
    unexpected = [p.name for p in store.final.iterdir() if p.name not in known]
    seen = set()
    for row in plan['initial'] + plan['replacements']:
        gid = row['identity']['generation_id']
        require(gid not in seen, 'Duplicate generation ID in frozen run')
        seen.add(gid)
        folder = store.final / gid
        state = store.state(gid)['status']
        states[state] += 1
        if not folder.is_dir() or (state == 'FAILED_PERMANENT' and not strict):
            if state == 'SUCCEEDED':
                issues.append({'generation_id': gid, 'reason': 'Missing committed folder'})
            continue
        try:
            result = read_json(folder / 'result.json')
            if strict:
                job = by_id[row['job_id']]
                result = audit_folder(folder, job, prepare(job, args.dataset, args.manifest.parent),
                                      row['identity'])
            require(result['generation_id'] == gid and result['job_id'] == row['job_id'],
                    'Committed identity mismatch')
            rows.append(result)
            good_by_class[result['input']['category']] += 1
        except (ValueError, KeyError, OSError, TypeError) as exc:
            issues.append({'generation_id': gid, 'reason': str(exc)})
    summary = {'plan_id': plan['plan_id'], 'planned': len(plan['initial']),
               'replacements': len(plan['replacements']), 'successes': len(rows),
               'classes': dict(sorted(good_by_class.items())), 'states': dict(states),
               'issues': issues, 'other_plan_outputs': len(unexpected), 'quality_accepted':
               sum(r['quality_status'] == 'QUALITY_ACCEPTED' for r in rows),
               'training_approved': 0, 'independent_audit': strict}
    if rows:
        samples = [r['execution_seconds'] for r in rows]
        summary.update(mean_job_seconds=statistics.mean(samples), median_job_seconds=statistics.median(samples),
                       outside_changed_pixels=sum(r['metrics']['outside_changed'] for r in rows),
                       peak_rss_kib=max(r['resources_after']['peak_rss_kib'] for r in rows),
                       peak_worker_swap_kib=max(r['resources_after']['process_swap_kib'] for r in rows))
    events = args.output / 'events.jsonl'
    if events.is_file():
        sessions, relevant, malformed = set(), [], 0
        for line in events.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if record.get('event') == 'RUN_START' and record.get('plan_id') == plan['plan_id']:
                sessions.add(record['session'])
            if record.get('session') in sessions:
                relevant.append(record)
        counts = Counter(r['event'] for r in relevant)
        resources = [r for r in relevant if 'ram_available_kib' in r]
        stages = [r for r in relevant if r['event'] == 'RUN_END']
        summary.update(diffusion_calls=counts['DIFFUSION_BEGIN'], model_loads_all_sessions=counts['MODEL_LOADED'],
                       reused_events=counts['REUSED'], resource_blocks=counts['RESOURCE_BLOCKED'],
                       retryable_failures=counts['FAILED_RETRYABLE'], permanent_failures=counts['FAILED_PERMANENT'],
                       event_records_malformed=malformed)
        if stages:
            summary['finished_sessions_wall_seconds'] = sum(r['wall_seconds'] for r in stages)
        if resources:
            fields = ('rss_kib', 'peak_rss_kib', 'process_swap_kib', 'ram_available_kib',
                      'system_swap_used_kib', 'cpu_seconds', 'disk_available_bytes')
            write_csv(reports / 'resources.csv', [
                {'at': r['at'], 'event': r['event'], 'session': r['session'],
                 'job_id': r.get('job_id', ''), **{key: r.get(key) for key in fields}}
                for r in resources])
            summary.update(resource_peak_rss_kib=max(r['peak_rss_kib'] for r in resources),
                           minimum_ram_available_kib=min(r['ram_available_kib'] for r in resources),
                           resource_peak_worker_swap_kib=max(r['process_swap_kib'] for r in resources))
    if by_id:
        initial = Counter(by_id[r['job_id']]['category'] for r in plan['initial'])
        replacements = Counter(by_id[r['job_id']]['category'] for r in plan['replacements'])
        write_csv(reports / 'category_counts.csv', [
            {'category': c, 'initial': quantity, 'replacements': replacements[c],
             'integrity_passed': good_by_class[c], 'remaining': max(0, quantity - good_by_class[c])}
            for c, quantity in sorted(initial.items())])
    durable_json(reports / ('audit.json' if strict else 'summary.json'), summary)
    atomic_text(reports / 'generation_manifest.jsonl', ''.join(encode(row) + '\n' for row in rows))
    representatives = {}
    for r in rows:
        representatives.setdefault(r['input']['category'], r)
    html = '<!doctype html><meta charset="utf-8"><title>R13 review</title><h1>R13 actual generated images</h1>'
    for category, r in sorted(representatives.items()):
        gid = r['generation_id']
        html += (f'<h2>{escape(category)}</h2><p>{escape(r["input"]["defect_type"])} '
                 f'{escape(r["input"]["target_view"])} · {escape(r["quality_status"])}</p>'
                 f'<img loading="lazy" width="1024" src="../jobs/{gid}/comparison.png" alt="{escape(category)}">')
    atomic_text(reports / 'index.html', html)
    return summary


def run(args, jobs, model_cfg, model_ref, policy, execution, event):
    plan, plan_path = plan_store(args, jobs, model_ref, policy, execution)
    store = Store(args.output)
    editor = Editor(model_cfg, execution, event)
    by_id = {j['job_id']: j for j in jobs}
    start = perf_counter()
    runtime = configure_runtime(execution['threads'])
    event('RUN_START', plan_id=plan['plan_id'], **runtime, **resource_sample(args.output))
    pending = plan['initial'] + plan['replacements']
    yielded = 0
    with monitor(args.output, execution['resource_interval'], event):
        for row in pending:
            before = store.state(row['identity']['generation_id'])
            status = process_job(store, row, by_id[row['job_id']], args, editor, event, execution)
            if status == 'RESOURCE_BLOCKED':
                break
            if status == 'SUCCEEDED' and before['status'] != 'SUCCEEDED':
                yielded += 1
            if args.yield_after and yielded >= args.yield_after:
                break
            if status in TERMINAL and not args.job_id and args.per_class and args.limit is None:
                used = {r['job_id'] for r in pending}
                existing = next((r for r in plan['replacements'] if r['replaces'] == row['job_id']), None)
                remaining = [by_id[j] for j in plan['candidate_job_ids'] if j not in used
                             and by_id[j]['category'] == by_id[row['job_id']]['category']]
                if remaining and existing is None and len(plan['replacements']) < args.max_replacements:
                    chosen = select(remaining, args.selection_seed, 1)[0]
                    entry = {'job_id': chosen['job_id'], 'identity': generation_identity(
                        chosen, model_ref, policy, execution, args.seed), 'replaces': row['job_id'],
                        'reason': status}
                    plan['replacements'].append(entry)
                    pending.append(entry)
                    durable_json(plan_path, plan)
                    durable_json(args.output / 'run_manifest.json', plan)
                    event('REPLACEMENT', **entry)
    summary = reporting(args, plan, store, by_id)
    summary.update(model_loads=editor.loads, wall_seconds=perf_counter() - start)
    event('RUN_END', **(summary | resource_sample(args.output)))
    durable_json(args.output / 'reports/last_run.json', summary)
    print(encode(summary))
    return int(summary['successes'] < summary['planned'] and not args.yield_after)


def main(argv=None):
    args = parse(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    model, execution = settings(args)
    event = Events(args.output, args.worker_id, args.pause_at)
    with machine_lock(args.output / '.lock'):
        if args.command == 'diagnose':
            result = {'resources': resource_sample(args.output), 'model': footprint(model),
                      'python': sys.version, 'kernel': os.uname().release}
            durable_json(args.output / 'diagnostics.json', result)
            print(encode(result))
            return 0
        if args.command in ('audit', 'stats'):
            plan = read_json(args.output / 'run_manifest.json')
            jobs = load_manifest(args.manifest) if args.command == 'audit' else []
            if args.command == 'audit':
                require(file_sha(args.manifest) == plan['signature']['input_sha256'], 'Audit manifest changed')
            result = reporting(args, plan, Store(args.output), {j['job_id']: j for j in jobs},
                               strict=args.command == 'audit')
            print(encode(result))
            return int(bool(result['issues']))
        jobs = load_manifest(args.manifest)
        if args.command == 'validate':
            start = perf_counter()
            failures = []
            for job in candidates(jobs, args):
                try:
                    prepare(job, args.dataset, args.manifest.parent)
                except (OSError, ValueError) as exc:
                    failures.append({'job_id': job['job_id'], 'reason': str(exc)})
            receipt = {'valid': len(candidates(jobs, args)) - len(failures), 'failures': failures,
                       'input_sha256': file_sha(args.manifest), 'seconds': perf_counter() - start}
            durable_json(args.output / 'input_validation.json', receipt)
            print(encode(receipt))
            return int(bool(failures))
        if args.command == 'plan' or args.dry_run:
            planned, _ = selected_plan(jobs, args)
            receipt = {'input_sha256': file_sha(args.manifest), 'ids': [j['job_id'] for j in planned],
                       'classes': dict(Counter(j['category'] for j in planned)),
                       'types': dict(Counter(j['defect_type'] for j in planned)),
                       'views': dict(Counter(j['target_view'] for j in planned)),
                       'evidence': dict(Counter(j['evidence_level'] for j in planned))}
            durable_json(args.output / 'selection.json', receipt)
            print(encode(receipt))
            return 0
        lock = Path('/tmp') / f'uns-anomaly-r13-{os.getuid()}.lock'
        with machine_lock(lock):
            policy = tomllib.loads(args.prompts.read_text())
            return run(args, jobs, model, footprint(model), policy, execution, event)


if __name__ == '__main__':
    sys.exit(main())
