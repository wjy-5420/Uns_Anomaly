"""Run and compare independent E9 samples on the official AnomalyAny model."""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from PIL import Image, ImageDraw
import torch

from fiveview.anomalyany_batch import EditSample
from fiveview.anomalyany_cpu import AnomalyAnyCPU, REVISION
from fiveview.output import png, write_json
from fiveview.preview import severe_guide, token_index
from fiveview.roi import file_sha, product_input
from fiveview.scratch import narrow_scratch_guide, repeat_metrics, scratch_calibration
from scripts.eraser_quality import luminance, references

SIZE, STEPS, FRACTION = 128, 4, .25
NORMAL = 'a photo of an eraser'
PROMPT = f'{NORMAL} with severe large scratch'
CASES = (
    'eraser/OK/S0020/20231004154631', 'eraser/OK/S0021/20231004154659',
    'eraser/OK/S0022/20231004154717', 'eraser/OK/S0023/20231004154731',
    'eraser/OK/S0024/20231004154746',
)
# Allow one 8-bit quantization level for different batch-shaped CPU kernels.
# Require unchanged non-mask pixels and exact cross-run isolation at fixed B.
MAX_CHANNEL_ERROR = 1


def raster_sha(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def make_inputs(data, tokenizer, count):
    typical, _ = scratch_calibration(references(data))
    rows = {}
    for case in CASES[:count]:
        product, images = product_input(data, case)
        image = images[0]
        mask, _, (left, top, right, bottom) = severe_guide(image, 'HS', 42, 256)
        mask, guide = narrow_scratch_guide(image, mask, 42, typical)
        region = np.s_[top:bottom, left:right]
        sample = EditSample(image[region], mask[region], PROMPT, NORMAL, PROMPT,
                            token_index(tokenizer, PROMPT, 'scratch'), 42, guide[region])
        rows[product.serial] = (sample, image, mask, region, file_sha(product.captures[0].image))
    return rows


def run(args):
    torch.set_num_threads(4)
    output = args.output.resolve()
    if args.data.resolve() in (output, *output.parents):
        raise ValueError('Output must be outside the original dataset')
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'manifest.json').exists():
        raise FileExistsError(f'Choose a fresh output directory: {output}')
    device = torch.device(args.device)
    cuda = device.type == 'cuda'
    if (args.retry_oom or args.cuda_memory_fraction is not None) and not cuda:
        raise ValueError('OOM split and memory fraction are CUDA-only options')
    if cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    if cuda:
        if args.cuda_memory_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, device)
        free, total = torch.cuda.mem_get_info(device)
    else:
        free = total = None

    def synchronize():
        if cuda:
            torch.cuda.synchronize(device)

    state = dict(mode=args.mode, torch=torch.__version__, device=str(device), dtype='float32',
                 cuda_build=torch.version.cuda, cuda_device=torch.cuda.get_device_name(device) if cuda else None,
                 free_vram_bytes=free, total_vram_bytes=total,
                 cuda_allocator_cap_bytes=int(total * args.cuda_memory_fraction)
                 if cuda and args.cuda_memory_fraction is not None else None,
                 cuda_memory_fraction=args.cuda_memory_fraction, warmup_calls=0,
                 clip_enabled=args.clip, clip_dtype=args.clip_dtype if args.clip else None,
                 clip_checkpoint=args.clip_checkpoint,
                 weight_variant='fp16', upstream=REVISION, threads=torch.get_num_threads(),
                 size=SIZE, steps=args.steps, edit_fraction=FRACTION, iterations=args.iterations, calls=[],
                 cuda_peak_allocated=None, cuda_peak_reserved=None)

    def save_state():
        state['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json(args.output / 'manifest.json', state)

    save_state()
    synchronize()
    start = monotonic()
    weight_root = args.models / 'weights/stable-diffusion-v1-5'
    editor = AnomalyAnyCPU(args.models / 'third_party/anomalyany', weight_root,
                           args.models / 'weights/ViT-L-14.pt', variant='fp16',
                           use_clip_loss=args.clip, release_text_encoder=False,
                           iterations=args.iterations, device=device,
                           clip_dtype=getattr(torch, args.clip_dtype),
                           clip_checkpoint=args.clip_checkpoint)
    synchronize()
    state['load_seconds'] = monotonic() - start
    if cuda:
        state.update(cuda_loaded_allocated=torch.cuda.memory_allocated(device),
                     cuda_loaded_reserved=torch.cuda.memory_reserved(device))
    state['parameters'] = {}
    for name in ('unet', 'vae', 'text_encoder'):
        param = next(getattr(editor.pipeline, name).parameters())
        state['parameters'][name] = dict(device=str(param.device), dtype=str(param.dtype))
    if args.clip:
        state['clip_weights_sha256'] = file_sha(args.models / 'weights/ViT-L-14.pt')
        parameters = list(editor.pipeline.cpu_clip_loss.model.parameters())
        state['parameters']['clip'] = dict(device=str(parameters[0].device),
                                           dtypes=sorted({str(p.dtype) for p in parameters}))
    state['weights_sha256'] = {str(p.relative_to(weight_root)): file_sha(p) for p in sorted(
        weight_root.rglob('*.safetensors'))}
    inputs = make_inputs(args.data, editor.pipeline.tokenizer, 5 if args.mode in ('b1-5', 'batch5') else 2)
    keys = tuple(inputs)
    save_state()

    def execute(name, order, changed_seed=False, batch=True):
        traces, unet, unet_placement, clip = Counter(), Counter(), Counter(), []
        selection = [inputs[key][0] for key in order]
        if changed_seed:
            selection[0] = replace(selection[0], seed=43)

        def observe_unet(_, values):
            tensor = values[0]
            unet.update([str(list(tensor.shape))])
            unet_placement.update([f'{tensor.device}/{tensor.dtype}'])

        hook = editor.pipeline.unet.register_forward_pre_hook(observe_unet)
        call = dict(name=name, requested=len(order), attempted_tensor_batch=len(order) if batch else 1,
                    order=order, samples=[], attempts=[])
        if cuda and not state['calls']:
            torch.cuda.reset_peak_memory_stats(device)
        synchronize()
        run_kwargs = dict(size=SIZE, steps=args.steps, edit_fraction=FRACTION,
                          enable_clip_guidance=args.clip)
        start = monotonic()
        try:
            if batch:
                options = dict(run_kwargs,
                               trace=lambda name, shape: traces.update([f'{name} {shape}']),
                               trace_clip=lambda i, event: clip.append(dict(event, key=order[i])))
                if args.retry_oom:
                    images = editor.edit_batch_with_retry(selection, observe_attempt=call['attempts'].append, **options)
                else:
                    images = editor.edit_batch(selection, **options)
            else:
                sample, = selection
                images = [editor.edit(
                    sample.image, sample.mask, prompt=sample.prompt, normal_prompt=sample.normal_prompt,
                    detailed_prompt=sample.detailed_prompt, token_index=sample.token_index, seed=sample.seed,
                    guide_image=sample.guide_image, **run_kwargs,
                    trace_clip=lambda event: clip.append(dict(event, key=order[0])))]
            synchronize()
            if args.retry_oom and batch:
                call['successful_sizes'] = [a['size'] for a in call['attempts'] if a['status'] == 'ok']
                call['successful_tensor_batch'] = max(call['successful_sizes'])
            else:
                call['successful_tensor_batch'] = len(images)
        except (MemoryError, RuntimeError) as exc:
            description = str(exc)
            if not isinstance(exc, MemoryError) and not any(token in description.lower() for token in (
                    'out of memory', 'cannot allocate memory', 'defaultcpuallocator')):
                raise
            call.update(successful_tensor_batch=None, oom=description)
            images = None
        finally:
            hook.remove()
            if cuda:
                state.update(cuda_peak_allocated=torch.cuda.max_memory_allocated(device),
                             cuda_peak_reserved=torch.cuda.max_memory_reserved(device))
            call.update(generation_seconds=monotonic() - start, tensor_shapes=dict(traces),
                        unet_calls=dict(unet), unet_placement=dict(unet_placement), clip_calls=clip)
            state['calls'].append(call)
            save_state()
        if images is None:
            return False

        with TemporaryDirectory(dir=args.output) as staging:
            directory = Path(staging) / name
            directory.mkdir()
            for key, sample, edited in zip(order, selection, images, strict=True):
                _, image, mask, region, source_sha = inputs[key]
                result = image.copy()
                result[region] = edited
                changed = np.any(result != image, axis=-1)
                path = directory / f'{key}.png'
                png(path, result)
                png(directory / f'{key}-mask.png', mask.astype(np.uint8) * 255)
                png(directory / f'{key}-source.png', image)
                y, x = np.nonzero(changed)
                call['samples'].append(dict(
                    key=key, seed=sample.seed, source_sha256=source_sha, prompt=sample.prompt,
                    normal_prompt=sample.normal_prompt, detailed_prompt=sample.detailed_prompt,
                    mask_sha256=file_sha(directory / f'{key}-mask.png'), guide_rgb_sha256=raster_sha(sample.guide_image),
                    crop_rgb_sha256=raster_sha(sample.image), output_sha256=file_sha(path),
                    changed_pixels=len(x), outside_changed=int((changed & ~mask).sum()),
                    changed_centroid=[float(x.mean()), float(y.mean())] if len(x) else None,
                    quality=repeat_metrics(luminance(result) - luminance(image), mask),
                ))
            directory.rename(args.output / name)
        save_state()
        return True

    if args.mode.startswith('b1'):
        for key in keys:
            if not execute(f'single-{key}', (key,), batch=False):
                raise RuntimeError('Single-image run ran out of memory; see manifest.json')
    elif args.mode == 'batch2':
        if not execute('batch2', keys):
            raise RuntimeError('Batch 2 ran out of memory; see manifest.json')
        if not args.skip_isolation:
            if not execute('reversed', keys[::-1]):
                raise RuntimeError('Reverse-order batch ran out of memory; see manifest.json')
            if not args.reverse_only and not execute('seed-43', keys, changed_seed=True):
                raise RuntimeError('Seed intervention ran out of memory; see manifest.json')
    elif not execute('batch5', keys):
        raise RuntimeError('Batch 5 ran out of memory; see manifest.json')


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'))


def difference(a, b):
    delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return dict(exact=bool(not delta.any()), differing_pixels=int((delta.max(axis=-1) > 0).sum()),
                max_channel_error=int(delta.max()), mean_channel_error=float(delta.mean()),
                within_tolerance=bool(delta.max() <= MAX_CHANNEL_ERROR))


def compare(out):
    rows = {}
    for mode in ('b1-2', 'b1-5', 'batch2', 'batch5'):
        path = out / mode / 'manifest.json'
        if path.exists():
            rows[mode] = json.loads(path.read_text())
    comparisons = []
    visuals = []
    for mode in ('batch2', 'batch5'):
        if mode not in rows:
            continue
        baseline_mode = 'b1-2' if mode == 'batch2' and 'b1-2' in rows else 'b1-5'
        if baseline_mode not in rows:
            raise ValueError(f'Run {baseline_mode} before comparing {mode}')
        baseline = {s['key']: s for c in rows[baseline_mode]['calls'] for s in c['samples']}
        for field in ('device', 'dtype', 'torch', 'parameters', 'size', 'steps', 'edit_fraction',
                      'iterations', 'threads', 'upstream', 'weight_variant', 'weights_sha256',
                      'clip_enabled', 'clip_dtype',
                      'clip_weights_sha256', 'clip_checkpoint'):
            default = False if field == 'clip_checkpoint' else None
            if rows[mode].get(field, default) != rows[baseline_mode].get(field, default):
                raise ValueError(f'Run configuration mismatch for {mode}: {field}')
        for call in rows[mode]['calls']:
            for sample in call['samples']:
                key = sample['key']
                name = call['name']
                directory = out / mode / name
                candidate_path = directory / f'{key}.png'
                expected_path = out / baseline_mode / f'single-{key}' / f'{key}.png'
                reference = baseline[key]
                if (file_sha(candidate_path) != sample['output_sha256'] or
                        file_sha(expected_path) != reference['output_sha256']):
                    raise ValueError(f'Output hash mismatch for {name}/{key}')
                candidate = read_rgb(candidate_path)
                expected = read_rgb(expected_path)
                for field in ('source_sha256', 'mask_sha256', 'guide_rgb_sha256', 'crop_rgb_sha256',
                              'prompt', 'normal_prompt', 'detailed_prompt'):
                    if sample[field] != reference[field]:
                        raise ValueError(f'Input mismatch for {name}/{key}: {field}')
                source = read_rgb(directory / f'{key}-source.png')
                mask = read_rgb(directory / f'{key}-mask.png')[..., 0] > 0
                actual_edit = np.any(candidate != source, axis=-1)
                expected_edit = np.any(expected != source, axis=-1)
                if int((actual_edit & ~mask).sum()) != sample['outside_changed']:
                    raise ValueError(f'Outside-pixel count differs from saved PNG for {name}/{key}')
                union = (actual_edit | expected_edit).sum()
                center_shift = None
                if sample['changed_centroid'] is not None and reference['changed_centroid'] is not None:
                    center_shift = float(np.linalg.norm(
                        np.array(sample['changed_centroid']) - reference['changed_centroid']))
                comparison = dict(mode=name, key=key, seed=sample['seed'],
                                  matched_seed=sample['seed'] == reference['seed'],
                                  outside_changed=sample['outside_changed'],
                                  single=difference(candidate, expected),
                                  within_mask=difference(candidate[mask], expected[mask]),
                                  edit_support_iou=float((actual_edit & expected_edit).sum() / union)
                                  if union else None,
                                  edit_centroid_shift_px=center_shift, batch2_isolation=None)
                if name in ('reversed', 'seed-43'):
                    base_batch = read_rgb(out / 'batch2/batch2' / f'{key}.png')
                    comparison['batch2_isolation'] = difference(candidate, base_batch)
                comparisons.append(comparison)
                if name in ('batch2', 'batch5'):
                    y, x = np.nonzero(mask)
                    region = np.s_[max(0,y.min()-16):y.max()+17,max(0,x.min()-16):x.max()+17]
                    delta = np.minimum(np.abs(candidate.astype(np.int16) - expected.astype(np.int16)) * 16, 255)
                    visuals.append((f'{name} / S{key}', *(item[region] for item in (
                        source, expected, candidate, delta.astype(np.uint8)))))
    if visuals:
        sheet = Image.new('RGB', (800, 114 * len(visuals) + 24), 'white')
        draw = ImageDraw.Draw(sheet)
        for i, title in enumerate(('Source', 'Single', 'Batch', '16x difference')):
            draw.text((i * 200 + 4, 4), title, fill='black')
        for i, (label, *images) in enumerate(visuals):
            top = 24 + i * 114
            draw.text((4, top), label, fill='black')
            for j, array in enumerate(images):
                image = Image.fromarray(array)
                image.thumbnail((196, 96))
                sheet.paste(image, (j * 200, top + 16))
        sheet.save(out / 'comparison.png')
    write_json(out / 'comparison.json', dict(max_channel_tolerance=MAX_CHANNEL_ERROR,
                                             results=comparisons))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('b1-2', 'b1-5', 'batch2', 'batch5', 'compare'))
    parser.add_argument('--data', type=Path, default=Path.home() / 'MV/dataset/raw')
    parser.add_argument('--models', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--steps', type=int, default=STEPS)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--clip', action='store_true')
    parser.add_argument('--clip-dtype', choices=('float32', 'bfloat16'), default='float32')
    parser.add_argument('--clip-checkpoint', action='store_true')
    parser.add_argument('--skip-isolation', action='store_true')
    parser.add_argument('--reverse-only', action='store_true')
    parser.add_argument('--retry-oom', action='store_true')
    parser.add_argument('--cuda-memory-fraction', type=float)
    args = parser.parse_args()
    if args.mode == 'compare':
        compare(args.output)
    else:
        run(args)
