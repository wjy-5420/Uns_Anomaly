"""Resource measurement and resident AnomalyAny inference."""
from contextlib import contextmanager
import ctypes
import gc
import os
from pathlib import Path
import resource
import shutil
from threading import Event, Thread
from time import perf_counter

from ..anomalyany_cpu import AnomalyAnyCPU, REVISION, needs_clip_loss
from ..preview import token_index
from ..r12 import stable_key
from ..r12_validation import CONFIG, require
from ..roi import file_sha


class InferenceFault(RuntimeError):
    """Model initialization or invocation failed and needs a fresh editor."""


def release_heap():
    """Return eligible free pages to Linux with no change to live tensors."""
    trim = getattr(ctypes.CDLL(None), 'malloc_trim', None)
    return bool(trim(0)) if trim else False


def rss_kib():
    return next(int(line.split()[1]) for line in Path('/proc/self/status').read_text().splitlines()
                if line.startswith('VmRSS:'))


def resource_sample(output):
    mem = {}
    proc = {}
    for path, dest, keys in (
        ('/proc/meminfo', mem, {'MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree'}),
        ('/proc/self/status', proc, {'VmRSS', 'VmHWM', 'VmSwap'}),
    ):
        for line in Path(path).read_text().splitlines():
            key, _, text = line.partition(':')
            if key in keys:
                dest[key] = int(text.split()[0])
    group = next((l.split(':', 2)[2] for l in Path('/proc/self/cgroup').read_text().splitlines()
                  if l.startswith('0::')), '/')
    quota = []
    ram = []
    node = Path('/sys/fs/cgroup') / group.lstrip('/')
    for directory in (node, *node.parents):
        if directory == Path('/sys/fs'):
            break
        cfs = directory / 'cpu.max'
        if cfs.exists():
            maximum, period = cfs.read_text().split()
            if maximum != 'max':
                quota.append(int(maximum) / int(period))
        maximum = directory / 'memory.max'
        if maximum.exists() and (limit := maximum.read_text().strip()) != 'max':
            used = int((directory / 'memory.current').read_text())
            ram.append((int(limit) - used) // 1024)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        'logical_cpus': os.cpu_count(), 'affinity': sorted(os.sched_getaffinity(0)),
        'cpu_quota': min(quota) if quota else None, 'ram_total_kib': mem['MemTotal'],
        'ram_available_kib': min([mem['MemAvailable'], *ram]), 'system_swap_used_kib':
            mem['SwapTotal'] - mem['SwapFree'], 'process_swap_kib': proc.get('VmSwap', 0),
        'rss_kib': proc.get('VmRSS', 0), 'peak_rss_kib': proc.get('VmHWM', usage.ru_maxrss),
        'cpu_seconds': usage.ru_utime + usage.ru_stime,
        'disk_available_bytes': shutil.disk_usage(output).free,
    }


def resource_allowed(sample, execution):
    return (sample['ram_available_kib'] >= execution['min_available_mib'] * 1024
            and sample['disk_available_bytes'] >= execution['min_disk_mib'] * 1024**2)


@contextmanager
def monitor(output, interval, event):
    done = Event()

    def poll():
        while not done.wait(interval):
            event('RESOURCE', **resource_sample(output))

    observer = Thread(target=poll, daemon=True)
    observer.start()
    try:
        yield
    finally:
        done.set()
        observer.join()


def footprint(model):
    root = model['weights']
    source = model['source']
    variant = model['variant']
    require(source.is_dir() and root.is_dir(), 'Missing local model source or weights')
    required = (
        'model_index.json', 'unet/config.json', 'vae/config.json', 'text_encoder/config.json',
        'scheduler/scheduler_config.json', 'tokenizer/vocab.json', 'tokenizer/merges.txt',
        f'unet/diffusion_pytorch_model.{variant}.safetensors',
        f'vae/diffusion_pytorch_model.{variant}.safetensors',
        f'text_encoder/model.{variant}.safetensors',
    )
    for name in required:
        require((root / name).is_file(), f'Missing local model file {name}')
    weights = {}
    for path in sorted(root.rglob('*')):
        name = path.relative_to(root)
        if path.is_file() and name.parts[0] in {
            'model_index.json', 'unet', 'vae', 'text_encoder', 'tokenizer', 'scheduler'}:
            weights[str(name)] = file_sha(path)
    code = {name: file_sha(source / name) for name in (
        'clip_pipeline_attend_and_excite.py', 'utils/ptp_utils.py', 'clip_loss.py')}
    code['cpu_adapter'] = file_sha(Path(__file__).parents[1] / 'anomalyany_cpu.py')
    clip_needed = needs_clip_loss(CONFIG['steps'], CONFIG['edit_fraction'])
    if clip_needed:
        weights['clip_loss'] = file_sha(model['clip_weights'])
    return {'identifier': 'AnomalyAny/SD1.5 CPU FP32', 'revision': REVISION,
            'weights_fingerprint': stable_key(weights), 'code_fingerprint': stable_key(code),
            'component_hashes': weights, 'clip_loss_loaded': clip_needed,
            'checkpoint_variant': variant}


def prompts_for(policy, job):
    entry = policy['defects'][job['defect_type']]
    fields = {'category': job['category'].replace('_', ' '), 'phrase': entry['phrase']}
    normal = policy['normal'].format(**fields)
    edit = policy['edit'].format(**fields, normal=normal)
    return {'normal': normal, 'edit': edit, 'detailed': policy['detailed'].format(
        **fields, normal=normal, edit=edit), 'token': entry['token'], 'status': entry['status'],
        'meaning': entry['meaning']}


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


def configure_runtime(threads):
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = str(threads)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    require(torch.version.cuda is None, 'R13 requires a CPU-only PyTorch build')
    return {'torch_version': torch.__version__, 'threads': torch.get_num_threads(),
            'interop_threads': torch.get_num_interop_threads(), 'gradient_mode': 'upstream'}


class Editor:
    def __init__(self, model, execution, event, factory=AnomalyAnyCPU):
        self.model = model
        self.settings = execution
        self.event = event
        self.factory = factory
        self.editor = None
        self.loads = 0

    def close(self):
        self.editor = None
        gc.collect()
        release_heap()

    def get(self):
        if self.editor is not None and not self.settings['reload_each_job']:
            return self.editor, 0.0
        if self.editor is not None:
            self.close()
        start = perf_counter()
        self.event('MODEL_LOADING')
        self.editor = self.factory(
            self.model['source'], self.model['weights'], self.model['clip_weights'],
            variant=self.model['variant'], iterations=CONFIG['iterations'],
            use_clip_loss=needs_clip_loss(CONFIG['steps'], CONFIG['edit_fraction']),
            release_text_encoder=False,
        )
        self.loads += 1
        seconds = perf_counter() - start
        pipeline = self.editor.pipeline
        modules = {name: getattr(pipeline, name) for name in ('text_encoder', 'unet', 'vae')}
        parameters = {}
        for name, module in modules.items():
            if hasattr(module, 'parameters') and (param := next(module.parameters(), None)) is not None:
                parameters[name] = {'dtype': str(param.dtype), 'device': str(param.device)}
        self.event('MODEL_LOADED', seconds=seconds, load_count=self.loads,
                   components={name: id(module) for name, module in modules.items()},
                   parameters=parameters, clip_loss_active=needs_clip_loss(CONFIG['steps'], CONFIG['edit_fraction']))
        return self.editor, seconds

    def edit(self, prepared, job, identity, event, timings):
        try:
            editor, timings['model_loading'] = self.get()
        except (OSError, RuntimeError, ValueError, MemoryError) as exc:
            raise InferenceFault(str(exc)) from exc
        prompt = identity['prompt']
        token = token_index(editor.pipeline.tokenizer, prompt['edit'], prompt['token'])
        crop = job['crop']
        x0, y0, x1, y1 = crop
        start = perf_counter()
        event('DIFFUSION_BEGIN')
        try:
            patch = editor.edit(
                prepared.original[y0:y1, x0:x1], prepared.mask[y0:y1, x0:x1], prompt=prompt['edit'],
                normal_prompt=prompt['normal'], detailed_prompt=prompt['detailed'], token_index=token,
                size=CONFIG['size'], steps=CONFIG['steps'], seed=identity['seed'],
                edit_fraction=CONFIG['edit_fraction'], restore_attention=self.settings['restore_attention'])
        except (OSError, RuntimeError, ValueError, MemoryError) as exc:
            raise InferenceFault(str(exc)) from exc
        timings['diffusion'] = perf_counter() - start
        event('DIFFUSION_END', seconds=timings['diffusion'])
        start = perf_counter()
        output = prepared.original.copy()
        output[y0:y1, x0:x1] = patch
        timings['postprocess'] = perf_counter() - start
        if self.settings.get('trim_heap', True):
            start = perf_counter()
            before = rss_kib()
            gc.collect(0)
            trimmed = release_heap()
            timings['heap_trim'] = perf_counter() - start
            event('HEAP_TRIM', returned_pages=trimmed, seconds=timings['heap_trim'],
                  before_rss_kib=before, after_rss_kib=rss_kib())
        return output, token
