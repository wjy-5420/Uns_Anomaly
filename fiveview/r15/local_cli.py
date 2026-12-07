"""Commands for isolated R15 production workspaces."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tomllib
from types import SimpleNamespace

from ..anomalyany_cpu import REVISION
from ..r12 import encode
from ..r12_validation import require
from ..r13.engine import footprint, resource_sample
from ..r13.store import durable_json, machine_lock, read_json
from ..r14.client import config_runtime, graceful
from .local_candidates import (CAMPAIGN_WORKER, ERRORS, FIRST15, PARTITION, ROOT, TARGET, build_inputs, input_pin,
                               prepare_candidates, separate_output, workspace_inventory)
from .local_exchange import export, merge, package
from .local_run import MACHINE_LOCK, audit_run, busy, checkpoint_status, entries, import_legacy, pin_run, produce

DEFAULT_CONFIG = ROOT / 'configs/r15-local.local.toml'


def absolute(value):
    return Path(value).expanduser().resolve()


def discover(*paths):
    return next((path.resolve() for path in paths if path.exists()), paths[0].resolve())


def dependencies():
    import torch
    require(sys.platform == 'linux' and platform.machine() == 'x86_64' and sys.version_info[:2] == (3, 12),
            'Run with the setup_worker.sh Linux x86-64 Python 3.12 environment')
    uv = shutil.which('uv')
    require(uv is not None, 'uv is missing from PATH; see scripts/setup_worker.sh')
    for package_name, expected in {
        'torch': '2.5.1', 'torchvision': '0.20.1', 'diffusers': '0.30.3', 'transformers': '4.44.2',
        'openai-clip': '1.0.1', 'opencv-python-headless': '4.11.0.86',
        'pillow': '11.3.0', 'numpy': '1.26.4', 'accelerate': '0.34.2',
    }.items():
        require(version(package_name).split('+')[0] == expected,
                f'{package_name} {expected} required; rerun scripts/setup_worker.sh')
    require(torch.version.cuda is None and torch.version.hip is None, 'CPU-only PyTorch required')
    return {'python': sys.version.split()[0], 'uv': uv, 'cpu_torch': torch.__version__}


def model_reference(model):
    require(model['source'].is_dir(), f"AnomalyAny source missing: {model['source']}")
    require(model['weights'].is_dir(), f"Stable Diffusion weights missing: {model['weights']}")
    require(model['clip_weights'].is_file(), f"CLIP weights missing: {model['clip_weights']}")
    revision = subprocess.run(['git', '-C', str(model['source']), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True, check=False)
    require(revision.returncode == 0 and revision.stdout.strip() == REVISION,
            f"Expected AnomalyAny Git revision {REVISION} in {model['source']}")
    try:
        return footprint(model)
    except ValueError as exc:
        raise ValueError(f"{exc} under {model['weights']}") from exc


def workspace(config):
    separate_output(config.output, config.dataset, config.bundle, config.split,
                    config.model['source'], config.model['weights'], config.model['clip_weights'])
    require(config.dataset.is_dir(), f'Real-IAD dataset missing: {config.dataset}')
    require(config.bundle.is_dir(), f'R12 input bundle missing: {config.bundle} (see build-inputs)')
    config.output.mkdir(parents=True, exist_ok=True)
    require(not any(child.is_symlink() for child in config.output.iterdir()),
            f'Workspace files and directories must be local to {config.output}')
    local = {'worker_id': config.worker, 'dataset': str(config.dataset), 'bundle': str(config.bundle),
             'split': str(config.split) if config.split else None}
    path = config.output / 'workspace.json'
    if path.exists():
        require(read_json(path) == local, f'Workspace already belongs to another configuration: {path}')
    return path, local


def from_config(path):
    if not path.is_file():
        raise ValueError(f'Run configure first; local configuration missing: {path}')
    settings = tomllib.loads(path.read_text())['local']
    model, execution = config_runtime(path, None)
    worker = str(settings['worker_id'])
    require((worker in PARTITION or worker == CAMPAIGN_WORKER) and execution.get('trim_heap', True),
            'Invalid worker or heap trim configuration')
    for key, minimum in (('min_model_available_mib', 7400), ('min_available_mib', 1400), ('min_disk_mib', 1024)):
        require(execution[key] >= minimum, f'{key} must be at least {minimum}')
    policy = tomllib.loads((ROOT / 'configs/r13-prompts.toml').read_text())
    categories, target = (FIRST15, 100) if worker == CAMPAIGN_WORKER else (PARTITION[worker], TARGET)
    if worker == CAMPAIGN_WORKER:
        run_path = absolute(settings['output']) / 'run_manifest.json'
        if run_path.exists():
            existing = read_json(run_path)
            target = existing['target_per_category']
            require(existing['worker_id'] == worker and existing['categories'] == categories
                    and type(target) is int and target >= 100, 'Invalid campaign run quota')
    return SimpleNamespace(worker=worker, categories=categories, target=target,
                           model=model, execution=execution, policy=policy,
                           **{key: absolute(settings[key]) if key in settings else None
                              for key in ('dataset', 'output', 'bundle', 'split')})


def configure(args):
    from .__main__ import blockers, recommend, write_config

    home = Path.home() / 'Uns_Anomaly'
    worker = CAMPAIGN_WORKER if args.campaign else args.worker_id
    categories, target = (FIRST15, 100) if args.campaign else (PARTITION[worker], TARGET)
    dataset = args.dataset or discover(ROOT / 'dataset', Path.home() / 'MV/dataset')
    output = args.output or ROOT / 'outputs/local-production' / f'worker-{worker}'
    bundle = args.inputs or discover(ROOT / 'outputs/r15-inputs', home / 'outputs/r15-inputs')
    separate_output(output, dataset, bundle, args.split, args.config)
    separate_output(args.config, dataset, bundle, args.split)
    require(not args.config.exists(), f'Configuration exists: {args.config}')
    runtime = dependencies()
    model = {'source': args.source or discover(ROOT / 'third_party/anomalyany', home / 'third_party/anomalyany'),
             'weights': args.weights or discover(ROOT / 'weights/stable-diffusion-v1-5',
                                                  home / 'weights/stable-diffusion-v1-5'),
             'clip_weights': args.clip_weights or discover(ROOT / 'weights/ViT-L-14.pt',
                                                           home / 'weights/ViT-L-14.pt'), 'variant': 'fp16'}
    reference = model_reference(model)
    separate_output(output, model['source'], model['weights'], model['clip_weights'])
    output.mkdir(parents=True, exist_ok=True)
    sample = resource_sample(output)
    threads = args.threads if args.threads is not None else recommend(sample)
    require(1 <= threads <= recommend(sample), 'CPU threads exceed usable capacity')
    execution = dict(threads=threads, min_model_available_mib=7400, min_available_mib=1400,
                     min_disk_mib=1024, trim_heap=True, resource_interval=15,
                     storage='reference', change_threshold=2, restore_attention=True, reload_each_job=False)
    local = dict(worker_id=worker, dataset=dataset, output=output, bundle=bundle)
    if args.split:
        local['split'] = args.split
    config = SimpleNamespace(worker=worker, categories=categories, target=target, model=model,
                             execution=execution, dataset=dataset, output=output, bundle=bundle, split=args.split)
    path, owner = workspace(config)
    input_pin(bundle)
    data = workspace_inventory(config)
    report = readiness(config, sample, data, reference, runtime)
    with machine_lock(output / '.lock'):
        if not path.exists():
            durable_json(path, owner)
        write_config(args.config, model, execution, local=local)
    return report, bool(report['blockers'])


def readiness(config, sample, data, model, runtime):
    from .__main__ import blockers, recommend
    issues = blockers(sample, config.execution)
    if busy(MACHINE_LOCK):
        issues.append('MODEL_PROCESS_ACTIVE')
    pins = config.output / 'run_manifest.json'
    if pins.exists() and read_json(pins)['model'] != model:
        issues.append('MODEL_PIN_MISMATCH')
    volumes = {}
    for item in config.categories:
        normal = data.diagnostics['classes'].get(item, {}).get('normal', 0)
        masks = len(data.sources[item])
        volumes[item] = {'normal_captures': normal, 'eligible_ng_masks': masks}
        if normal < config.target or masks * 3 < config.target:
            issues.append(f'INPUT_CAPACITY_LOW:{item}')
    report_path = config.output / 'candidate_report.json'
    candidate_report = read_json(report_path)['categories'] if report_path.exists() else None
    if candidate_report:
        issues.extend(f'CANDIDATE_SHORTFALL:{item}' for item, row in candidate_report.items()
                      if row['target'] == config.target and row['shortfall']
                      and row['additional_capacity'] == 'EXHAUSTED')
    return {'status': 'BLOCKED' if issues else 'READY', 'blockers': issues, 'worker_id': config.worker,
            'categories': config.categories, 'dataset_inventory': volumes, 'execution': config.execution,
            'split_sha256': data.validator.split.sha256, 'model': model, 'dependencies': runtime,
            'resources': sample, 'recommended_threads': recommend(sample), 'checkpoint_jobs': len(entries(config.output)),
            'workspace_active': busy(config.output / '.lock'), 'candidate_report': candidate_report}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('configure', 'diagnose', 'prepare', 'produce', 'status', 'audit', 'reuse', 'package', 'extend'):
        q = sub.add_parser(name)
        q.add_argument('--config', type=absolute, default=DEFAULT_CONFIG)
        if name == 'configure':
            scope = q.add_mutually_exclusive_group(required=True)
            scope.add_argument('--worker-id', choices=PARTITION)
            scope.add_argument('--campaign', choices=('first15',))
            for option in ('dataset', 'output', 'source', 'weights', 'clip-weights', 'inputs', 'split'):
                q.add_argument(f'--{option}', type=absolute)
            q.add_argument('--threads', type=int)
        if name == 'produce':
            q.add_argument('--limit', type=int, help='Cap additional R13 job attempts for this invocation')
            q.add_argument('--use-prepared', action='store_true',
                           help='Start from the saved manifest; validate each candidate and add replacements on demand')
        if name in ('prepare', 'produce'):
            q.add_argument('--categories', nargs='+', help='Restrict this invocation to owned categories')
        if name == 'extend':
            q.add_argument('--per-category', type=int, required=True)
        if name == 'reuse':
            q.add_argument('--archive', type=absolute, required=True, help='Existing R14/R15 results directory')
        if name == 'package':
            q.add_argument('--output', type=absolute, required=True)
            q.add_argument('--materialized', action='store_true')
            q.add_argument('--allow-partial', action='store_true')
    bundle = sub.add_parser('build-inputs')
    for option in ('dataset', 'manifest', 'research', 'output'):
        bundle.add_argument(f'--{option}', type=absolute, required=True)
    bundle.add_argument('--campaign', choices=('first15',))
    merger = sub.add_parser('merge')
    merger.add_argument('--inputs', type=absolute, nargs=3, required=True)
    exp = sub.add_parser('export')
    exp.add_argument('--merged', type=absolute, required=True)
    exp.add_argument('--mode', choices=('reference', 'materialized'), default='reference')
    exp.add_argument('--use', choices=('exploratory', 'training'), default='exploratory')
    exp.add_argument('--split', type=absolute)
    exp.add_argument('--approvals', type=absolute)
    for q in (merger, exp):
        q.add_argument('--dataset', type=absolute, required=True)
        q.add_argument('--output', type=absolute, required=True)
        q.add_argument('--allow-partial', action='store_true')
    return p


def dispatch(args):
    command = args.command
    if command == 'configure':
        return configure(args)
    if command == 'build-inputs':
        report = build_inputs(args.dataset, args.manifest, args.research, args.output,
                              categories=FIRST15 if args.campaign else None)
        return report, bool(report['rejected'])
    if command == 'merge':
        report = merge(args.inputs, args.dataset, args.output)
        return report, bool(report['quarantined'] or (not args.allow_partial and any(report['shortfall'].values())))
    if command == 'export':
        return export(args.merged, args.dataset, args.output, mode=args.mode, use=args.use,
                      split_path=args.split, approvals_path=args.approvals, partial=args.allow_partial), False
    config = from_config(args.config)
    workspace(config)
    if command == 'status':
        return checkpoint_status(config), False
    if command == 'diagnose':
        runtime = dependencies()
        input_pin(config.bundle)
        report = readiness(config, resource_sample(config.output), workspace_inventory(config),
                           model_reference(config.model), runtime)
        return report, bool(report['blockers'])
    if command == 'extend':
        require(config.worker == CAMPAIGN_WORKER, 'Quota extension is available only for the first15 campaign')
        with machine_lock(config.output / '.lock'):
            path = config.output / 'run_manifest.json'
            run = read_json(path)
            previous = run['target_per_category']
            require(args.per_category >= previous, 'The production quota cannot decrease')
            if args.per_category > previous:
                run['target_per_category'] = args.per_category
                durable_json(path, run)
            return {'previous_per_category': previous, 'target_per_category': args.per_category,
                    'target': len(config.categories) * args.per_category}, False
    with machine_lock(config.output / '.lock'), graceful() as signal_stop:
        def stopped():
            return signal_stop.is_set() or (config.output / 'PAUSE').exists()

        data = workspace_inventory(config)
        run_path = config.output / 'run_manifest.json'
        categories = getattr(args, 'categories', None) or config.categories
        require(len(set(categories)) == len(categories) and set(categories) <= set(config.categories),
                'Requested categories must be unique and assigned to this worker')
        if command == 'prepare':
            input_pin(config.bundle)
            require(not run_path.exists() or read_json(run_path)['split_sha256'] == data.validator.split.sha256,
                    'Workspace split changed')
            _, report = prepare_candidates(config, data, dict.fromkeys(categories, config.target),
                                           preferred=entries(config.output), stop=stopped)
            return report, any(row['shortfall'] for row in report.values())
        if command in ('audit', 'package'):
            run = read_json(run_path)
            require(run['worker_id'] == config.worker and run['split_sha256'] == data.validator.split.sha256,
                    'Workspace assignment or split changed')
            if command == 'audit':
                _, report = audit_run(config, run, data.validator)
                durable_json(config.output / 'audit.json', report)
                return report, bool(report['failed'] or not report['passed'])
            return package(config, run, data, args.output, materialized=args.materialized,
                           partial=args.allow_partial), False
        dependencies()
        model = model_reference(config.model)
        if command == 'reuse':
            separate_output(config.output, args.archive)
            run = pin_run(config, model)
            report = import_legacy(config, run, data, args.archive)
            return report, bool(report['excluded'])
        require(args.limit is None or args.limit > 0, 'Attempt limit must be positive')
        with machine_lock(MACHINE_LOCK):
            run = pin_run(config, model)
            if stopped():
                return {'status': 'PAUSED'}, False
            report = produce(config, run, data, stopped, limit=args.limit, categories=categories,
                             use_prepared=args.use_prepared)
        incomplete = any(report['counts'][item] != config.target for item in categories)
        return report, bool(report['failed'] or (incomplete and args.limit is None and not stopped()))


def main(argv):
    args = parser().parse_args(argv)
    try:
        report, failed = dispatch(args)
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
        return 2 if failed else 0
    except ERRORS + (ImportError,) as exc:
        print(encode({'status': 'BLOCKED', 'error': str(exc)}), file=sys.stderr)
        return 2
