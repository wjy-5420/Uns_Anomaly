"""CPU worker provisioning and local readiness checks (no coordinator writes)."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]


def recommend(sample):
    capacity = len(sample['affinity'])
    if sample['cpu_quota'] is not None:
        capacity = min(capacity, math.floor(sample['cpu_quota']))
    return max(1, min(4, capacity))


def blockers(sample, execution):
    issues = []
    if sample['ram_available_kib'] < execution.get('min_model_available_mib', 7400) * 1024:
        issues.append('MODEL_RAM_LOW')
    if sample['disk_available_bytes'] < execution.get('min_disk_mib', 1024) * 1024**2:
        issues.append('DISK_LOW')
    if execution['threads'] > recommend(sample):
        issues.append('THREADS_ABOVE_INITIAL_POLICY')
    return issues


def absolute(value):
    return Path(value).expanduser().resolve()


def write_config(path, model, execution, *, local=None):
    # JSON string escaping is compatible with TOML basic strings for these paths.
    lines = ['[model]']
    lines.extend(f'{k} = {json.dumps(str(v), ensure_ascii=False)}' for k, v in model.items())
    lines.append('\n[execution]')
    lines.extend(f'{k} = {json.dumps(v)}' for k, v in execution.items())
    if local:
        lines.append('\n[local]')
        lines.extend(f'{k} = {json.dumps(str(v), ensure_ascii=False)}' for k, v in local.items())
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation: never replace a team's existing configuration.
    with path.open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(lines) + '\n')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    legacy_options = any(arg.split('=')[0] in ('--dataset', '--output', '--pin') for arg in argv)
    legacy = argv and ((argv[0] == 'diagnose' and legacy_options) or
                       (argv[0] == 'configure' and not any(
                           arg.split('=')[0] in ('--worker-id', '--campaign') for arg in argv)
                           and '--help' not in argv))
    if not legacy:
        from .local_cli import main as local_main
        return local_main(argv)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for command in ('configure', 'diagnose'):
        q = sub.add_parser(command)
        q.add_argument('--config', type=absolute, default=ROOT/'configs/r15-worker.local.toml')
        q.add_argument('--dataset', type=absolute, required=True)
        q.add_argument('--output', type=absolute, required=True)
        if command == 'configure':
            q.add_argument('--source', type=absolute, required=True)
            q.add_argument('--weights', type=absolute, required=True)
            q.add_argument('--clip-weights', type=absolute, required=True)
            q.add_argument('--threads', type=int)
        else:
            q.add_argument('--pin', type=absolute, help='Compare against an existing coordinator model pin')
    args = p.parse_args(argv)
    try:
        if sys.platform != 'linux' or platform.machine() != 'x86_64' or sys.version_info[:2] != (3, 12):
            raise ValueError('Requires Linux x86-64 and Python 3.12')
        from ..r13.engine import resource_sample, footprint
        from ..r14.client import config_runtime
        import torch
        if torch.version.cuda is not None or torch.version.hip is not None:
            raise ValueError('CPU-only PyTorch required')
        if not args.dataset.is_dir():
            raise ValueError('Dataset directory missing')
        args.output.mkdir(parents=True, exist_ok=True)
        sample = resource_sample(args.output)
        if args.command == 'configure':
            threads = recommend(sample) if args.threads is None else args.threads
            if not 1 <= threads <= recommend(sample):
                raise ValueError('Threads outside initial resource policy')
            model = dict(source=args.source, weights=args.weights, clip_weights=args.clip_weights, variant='fp16')
            execution = dict(threads=threads, min_model_available_mib=7400, min_available_mib=1400,
                             min_disk_mib=1024, trim_heap=True, resource_interval=15,
                             storage='reference', change_threshold=2, restore_attention=True, reload_each_job=False)
            reference = footprint(model)
            write_config(args.config, model, execution)
        else:
            model, execution = config_runtime(args.config, None)
            reference = footprint(model)
        issues = blockers(sample, execution)
        pin_match = None
        if getattr(args, 'pin', None):
            pin_match = json.loads(args.pin.read_text()) == reference
            if not pin_match:
                issues.append('MODEL_PIN_MISMATCH')
        print(json.dumps(dict(status='BLOCKED' if issues else 'LOCAL_PREFLIGHT_PASS', blockers=issues,
                              config=str(args.config), dataset=str(args.dataset), output=str(args.output),
                              dataset_content_verified=False, coordinator_verified=False,
                              inference_verified=False, pin_match=pin_match, model=reference,
                              resources=sample, recommended_threads=recommend(sample),
                              execution=execution), indent=2))
        return 2 if issues else 0
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        print(json.dumps({'status':'BLOCKED','error':str(exc)}), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
