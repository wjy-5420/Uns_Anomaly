"""Run and compare independent E9 samples on the official AnomalyAny model."""
import argparse
from collections import Counter
from dataclasses import replace
import gc
import hashlib
import json
from pathlib import Path
import resource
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
    args.output.mkdir(parents=True, exist_ok=True)
    state = dict(mode=args.mode, torch=torch.__version__, device='cpu', dtype='float32',
                 weight_variant='fp16', upstream=REVISION, threads=torch.get_num_threads(),
                 size=SIZE, steps=STEPS, edit_fraction=FRACTION, iterations=10, calls=[],
                 cuda_peak_allocated=None, cuda_peak_reserved=None)

    def save_state():
        state['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json(args.output / 'manifest.json', state)

    start = monotonic()
    weight_root = args.models / 'weights/stable-diffusion-v1-5'
    editor = AnomalyAnyCPU(args.models / 'third_party/anomalyany', weight_root,
                           args.models / 'weights/ViT-L-14.pt', variant='fp16',
                           use_clip_loss=False, release_text_encoder=False)
    state['load_seconds'] = monotonic() - start
    state['weights_sha256'] = {str(p.relative_to(weight_root)): file_sha(p) for p in sorted(
        weight_root.rglob('*.safetensors'))}
    inputs = make_inputs(args.data, editor.pipeline.tokenizer, 5 if args.mode in ('b1-5', 'batch5') else 2)
    keys = tuple(inputs)
    save_state()

    def execute(name, order, changed_seed=False, batch=True):
        traces, unet = Counter(), Counter()
        selection = [inputs[key][0] for key in order]
        if changed_seed:
            selection[0] = replace(selection[0], seed=43)
        hook = editor.pipeline.unet.register_forward_pre_hook(
            lambda _, values: unet.update([str(list(values[0].shape))]))
        call = dict(name=name, requested=len(order), attempted_tensor_batch=len(order) if batch else 1,
                    order=order, samples=[])
        start = monotonic()
        try:
            if batch:
                images = editor.edit_batch(selection, size=SIZE, steps=STEPS, edit_fraction=FRACTION,
                                           trace=lambda name, shape: traces.update([f'{name} {shape}']))
            else:
                sample, = selection
                images = [editor.edit(
                    sample.image, sample.mask, prompt=sample.prompt, normal_prompt=sample.normal_prompt,
                    detailed_prompt=sample.detailed_prompt, token_index=sample.token_index, seed=sample.seed,
                    size=SIZE, steps=STEPS, edit_fraction=FRACTION, guide_image=sample.guide_image)]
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
            call.update(generation_seconds=monotonic() - start, tensor_shapes=dict(traces), unet_calls=dict(unet))
            state['calls'].append(call)
            save_state()
        if images is None:
            return False

        directory = args.output / name
        directory.mkdir(exist_ok=True)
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
        save_state()
        return True

    if args.mode.startswith('b1'):
        for key in keys:
            if not execute(f'single-{key}', (key,), batch=False):
                break
    elif args.mode == 'batch2':
        if execute('batch2', keys):
            execute('reversed', keys[::-1])
            execute('seed-43', keys, changed_seed=True)
        else:
            gc.collect()
            for key in keys:
                execute(f'oom-retry-{key}', (key,), batch=False)
    elif not execute('batch5', keys):
        gc.collect()
        execute('oom-retry-batch2', keys[:2])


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
    for mode in ('b1-5', 'batch2', 'batch5'):
        path = out / mode / 'manifest.json'
        if path.exists():
            rows[mode] = json.loads(path.read_text())
    if 'b1-5' not in rows:
        raise ValueError('Run the single-image baseline before comparison')
    baseline = {s['key']: s for c in rows['b1-5']['calls'] for s in c['samples']}
    comparisons = []
    visuals = []
    for mode in ('batch2', 'batch5'):
        if mode not in rows:
            continue
        for field in ('device', 'dtype', 'size', 'steps', 'edit_fraction', 'iterations',
                      'threads', 'upstream', 'weights_sha256'):
            if rows[mode][field] != rows['b1-5'][field]:
                raise ValueError(f'Run configuration mismatch for {mode}: {field}')
        for call in rows[mode]['calls']:
            for sample in call['samples']:
                key = sample['key']
                name = call['name']
                directory = out / mode / name
                candidate_path = directory / f'{key}.png'
                expected_path = out / 'b1-5' / f'single-{key}' / f'{key}.png'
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
    parser.add_argument('mode', choices=('b1-5', 'batch2', 'batch5', 'compare'))
    parser.add_argument('--data', type=Path, default=Path.home() / 'MV/dataset/raw')
    parser.add_argument('--models', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'compare':
        compare(args.output)
    else:
        run(args)
