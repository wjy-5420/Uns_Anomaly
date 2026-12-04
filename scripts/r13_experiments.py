"""Reproduce R13 subprocess benchmarks and real SIGKILL recovery experiments."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
from time import monotonic, sleep

import numpy as np
from PIL import Image


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write(path, document):
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + '\n')


def command(args, mode, output, threads, ids, extra=()):
    parts = [sys.executable, '-m', 'fiveview.r13', mode, '--manifest', str(args.manifest),
             '--dataset', str(args.dataset), '--output', str(output), '--threads', str(threads)]
    if args.config:
        parts += ['--config', str(args.config)]
    for jid in ids:
        parts.extend(('--job-id', jid))
    return parts + list(extra)


def environment(threads):
    return {**os.environ, **{k: str(threads) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
            'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')}, 'HF_HUB_OFFLINE': '1',
            'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'}


def workload(args):
    selection = read(args.selection)
    ids = selection['ids']
    index = {j['job_id']: j for j in jsonl(args.manifest)}
    picked = []
    seen = set()
    for jid in ids:
        item = index[jid]
        if item['defect_type'] not in seen:
            seen.add(item['defect_type'])
            picked.append(jid)
        if len(picked) == 3:
            break
    if len(picked) != 3:
        raise ValueError('Need at least three distinct defect codes')
    return picked


def benchmark(args):
    ids = workload(args)
    conditions = [('resident-1', 1, ()), ('resident-2', 2, ()), ('resident-4', 4, ()),
                  ('reload-4', 4, ('--reload-each-job',)),
                  ('copy-4', 4, ('--storage', 'copy')),
                  ('retained-attention-4', 4, ('--keep-attention',)),
                  ('no-trim-4', 4, ('--no-heap-trim',))]
    if args.condition:
        conditions = [row for row in conditions if row[0] in args.condition]
    write(args.output / 'workload.json', {'warmup': ids[0], 'measured': ids[1:]})
    for label, threads, options in conditions:
        folder = args.output / label
        folder.mkdir(exist_ok=True)
        plan = folder / 'run_manifest.json'
        stats = folder / 'reports/last_run.json'
        cmd = command(args, 'benchmark', folder, threads, ids, options)
        if not stats.exists():
            if plan.exists():
                cmd += ['--resume']
            with (folder / 'process.log').open('a') as log:
                completed = subprocess.run(cmd, env=environment(threads), stdout=log,
                                           stderr=subprocess.STDOUT, check=False)
            if not stats.exists():
                raise RuntimeError(f'{label} exited {completed.returncode} without a receipt')
        print(label, read(stats)['successes'], flush=True)
        aggregate(args.output, ids)


def aggregate(root, ids):
    reports = {}
    images = {}
    for folder in sorted(root.iterdir()):
        report = folder / 'reports/generation_manifest.jsonl'
        if not report.exists():
            continue
        results = {r['job_id']: r for r in jsonl(report)}
        measured = [results[jid] for jid in ids[1:] if jid in results]
        events = jsonl(folder / 'events.jsonl')
        resources = [e for e in events if 'system_swap_used_kib' in e]
        if not resources:
            continue
        loads = [e for e in events if e['event'] == 'MODEL_LOADED']
        timings = {key: statistics.mean(r['timings'].get(key, 0) for r in measured)
                   for key in measured[0]['timings']} if measured else {}
        average = statistics.mean(r['execution_seconds'] for r in measured) if measured else None
        images[folder.name] = {j: folder / 'jobs' / r['generation_id'] / 'generated.png'
                               for j, r in results.items()}
        reports[folder.name] = {
            'warmup_job': ids[0], 'warmup_passed': ids[0] in results, 'measured_count': len(measured),
            'measured_failures': len(ids[1:]) - len(measured), 'mean_seconds': average,
            'throughput_per_hour': 3600 / average if average else None,
            'model_load_seconds_all': [e['seconds'] for e in loads],
            'component_id_sets': len({tuple(e['components'].values()) for e in loads}),
            'mean_cpu_core_percent': 100 * statistics.mean(r['cpu_seconds'] / r['execution_seconds']
                                                            for r in measured) if measured else None,
            'timings_mean': timings, 'peak_rss_kib': max(e['peak_rss_kib'] for e in resources),
            'minimum_available_ram_kib': min(e['ram_available_kib'] for e in resources),
            'system_swap_delta_kib': resources[-1]['system_swap_used_kib'] - resources[0]['system_swap_used_kib'],
            'peak_worker_swap_kib': max(e['process_swap_kib'] for e in resources),
            'resource_blocks': sum(e['event'] == 'RESOURCE_BLOCKED' for e in events),
            'trim_rss_recovered_kib': [e['before_rss_kib'] - e['after_rss_kib']
                                       for e in events if e['event'] == 'HEAP_TRIM'
                                       and 'before_rss_kib' in e],
            'persisted_bytes_measured': sum(p.stat().st_size for r in measured
                                           for p in (folder / 'jobs' / r['generation_id']).iterdir()),
        }
    baseline = images.get('resident-4', {})
    for label, paths in images.items():
        comparisons = {}
        for jid in ids[1:]:
            if jid in baseline and jid in paths:
                with Image.open(baseline[jid]) as base, Image.open(paths[jid]) as target:
                    delta = np.abs(np.asarray(base).astype(np.int16) - np.asarray(target).astype(np.int16))
                comparisons[jid] = {'differing_pixels': int(np.count_nonzero(delta.max(axis=2))),
                                    'max_abs_channel_delta': int(delta.max())}
        reports[label]['pixel_comparison_vs_resident_4'] = comparisons
    write(root / 'benchmark_report.json', reports)


def recovery(args):
    from hashlib import file_digest
    ids = workload(args)
    output = args.output / 'actual-worker'
    output.mkdir(exist_ok=True)
    traces = []
    common = ('--max-retries', '4')
    history = output / 'events.jsonl'
    threads = args.threads

    def newest(event, cursor):
        return next((row for row in jsonl(history)[cursor:] if row['event'] == event), None)

    def cpu_ticks(pid):
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return int(fields[11]) + int(fields[12])

    log_path = args.output / 'process.log'
    for event, pause in (('BETWEEN_JOBS', True), ('DIFFUSION_BEGIN', False), ('SAVING', True),
                         ('PUBLISHED', True)):
        cursor = len(jsonl(history))
        extra = (*common, *(['--resume'] if cursor else []), *(['--pause-at', event] if pause else []))
        with log_path.open('a') as log:
            proc = subprocess.Popen(command(args, 'run', output, threads, ids, extra),
                                    env=environment(threads), stdout=log, stderr=subprocess.STDOUT)
            deadline = monotonic() + 480
            try:
                found = None
                while proc.poll() is None and monotonic() < deadline:
                    found = newest(event, cursor)
                    if found:
                        break
                    sleep(.1)
                if not found:
                    raise RuntimeError(f'Worker exited or timed out before {event}')
                executed_inside = None
                delta_ticks = None
                if not pause:
                    started_ticks = cpu_ticks(proc.pid)
                    sleep(2)
                    delta_ticks = cpu_ticks(proc.pid) - started_ticks
                    executed_inside = (delta_ticks > 0 and newest('DIFFUSION_END', cursor) is None
                                       and proc.poll() is None)
                    if not executed_inside:
                        raise RuntimeError('No active diffusion window to interrupt')
                os.kill(proc.pid, signal.SIGKILL)
                exit_code = proc.wait(timeout=15)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        gid = found['generation_id']
        published = output / 'jobs' / gid / 'generated.png'
        digest = None
        if published.exists():
            with published.open('rb') as stream:
                digest = file_digest(stream, 'sha256').hexdigest()
        traces.append({'checkpoint': event, 'exit_code': exit_code, 'pid': proc.pid, 'generation_id': gid,
                       'active_diffusion': executed_inside, 'diffusion_cpu_ticks_before_kill': delta_ticks,
                       'state': read(output / 'state' / f'{gid}.json'),
                       'partial_stage_exists': (output / 'staging' / gid).exists(), 'published_sha256': digest})
        write(args.output / 'recovery_report.json', {'interruptions': traces})
    with log_path.open('a') as log:
        for mode, extra in [('run', (*common, '--resume')), ('audit', ())]:
            subprocess.run(command(args, mode, output, threads, ids, extra),
                           env=environment(threads), stdout=log, stderr=subprocess.STDOUT, check=True)
    audit = read(output / 'reports/audit.json')
    rows = {r['generation_id']: r for r in jsonl(output / 'reports/generation_manifest.jsonl')}
    assert all(t['exit_code'] == -signal.SIGKILL for t in traces)
    assert traces[0]['state']['status'] == 'SUCCEEDED'
    assert traces[1]['state']['status'] == traces[2]['state']['status'] == traces[3]['state']['status'] == 'RUNNING'
    assert traces[2]['partial_stage_exists']
    assert all(rows[t['generation_id']]['output_image_sha256'] == t['published_sha256']
               for t in traces if t['published_sha256'])
    assert rows[traces[3]['generation_id']]['attempt'] == traces[3]['state']['attempts']
    assert audit['successes'] == len(ids) and not audit['issues']
    counts = Counter(e['event'] for e in jsonl(history))
    write(args.output / 'recovery_report.json', {'interruptions': traces,
          'successful_audit': audit, 'events': dict(counts), 'status': 'PASS'})
    print('Real SIGKILL recovery PASS', flush=True)


def storage(args):
    from hashlib import file_digest

    def digest(path):
        with path.open('rb') as stream:
            return file_digest(stream, 'sha256').hexdigest()

    samples = jsonl(args.production / 'reports/generation_manifest.jsonl')[:5]
    if not samples:
        raise ValueError('Need generated reference-mode samples')
    evidence = []
    for result in samples:
        job = result['input']
        gid = result['generation_id']
        target = job['target_view']
        reference = args.production / 'jobs' / gid
        output = args.output / gid
        output.mkdir(exist_ok=True)
        edited = reference / 'generated.png'
        if digest(edited) != result['output_image_sha256'] or result['identity']['storage'] != 'reference':
            raise ValueError(f'Invalid reference result {gid}')
        sources = {v: (args.dataset / p) for v, p in job['normal_images'].items() if v != target}
        started = monotonic()
        for view, path in sources.items():
            shutil.copyfile(path, output / f'{view}.jpg')
            with (output / f'{view}.jpg').open('rb') as stream:
                os.fsync(stream.fileno())
        extra_seconds = monotonic() - started
        for view, path in sources.items():
            assert digest(path) == digest(output / f'{view}.jpg') == job['normal_image_hashes'][view]
        reconstructed = {**{v: str(p) for v, p in sources.items()}, target: str(edited)}
        assert set(reconstructed) == {f'C{i}' for i in range(1, 6)}
        additional = sum((output / f'{v}.jpg').stat().st_size for v in sources)
        reference_size = sum(p.stat().st_size for p in reference.iterdir())
        evidence.append({'generation_id': gid, 'additional_copy_seconds': extra_seconds,
                         'reference_bytes': reference_size, 'copy_bytes': reference_size + additional,
                         'additional_normal_copy_bytes': additional, 'references': reconstructed})
    write(args.output / 'storage_report.json', {
        'samples': evidence, 'verified_normal_copies': 4 * len(evidence),
        'additional_copy_seconds': sum(r['additional_copy_seconds'] for r in evidence),
        'additional_normal_copy_bytes': sum(r['additional_normal_copy_bytes'] for r in evidence)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('benchmark', 'recovery', 'storage'))
    for key in ('manifest', 'dataset', 'selection', 'output', 'production'):
        p.add_argument('--' + key, type=Path, required=key in ('dataset', 'output'))
    p.add_argument('--config', type=Path)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--condition', action='append')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == 'storage':
        if args.production is None:
            p.error('Storage comparison requires --production')
        storage(args)
    else:
        if args.manifest is None or args.selection is None:
            p.error('Benchmark and recovery require --manifest and --selection')
        (benchmark if args.mode == 'benchmark' else recovery)(args)


if __name__ == '__main__':
    main()
