"""Tensor-batched denoising using the pinned AnomalyAny pipeline.

The upstream refinement has sample-dependent branches and single-sample
attention reductions. Keep those updates local to each sample.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from PIL import Image

from .anomalyany_cpu import clip_guidance


@dataclass(frozen=True)
class EditSample:
    image: np.ndarray
    mask: np.ndarray
    prompt: str
    normal_prompt: str
    detailed_prompt: str
    token_index: int
    seed: int
    guide_image: np.ndarray | None = None


def split_on_cuda_oom(samples, run, clear_cache, observe_attempt=None):
    """Retry contiguous sub-batches, after releasing the failed traceback."""
    from torch.cuda import OutOfMemoryError

    def attempt(chunk, offset):
        record = dict(offset=offset, size=len(chunk))
        try:
            result = run(chunk, offset)
        except OutOfMemoryError as error:
            if observe_attempt is not None:
                observe_attempt(dict(record, status='oom', error=str(error)))
            if len(chunk) == 1:
                raise
        else:
            if len(result) != len(chunk):
                raise RuntimeError('Batch returned the wrong number of outputs')
            if observe_attempt is not None:
                observe_attempt(dict(record, status='ok'))
            return list(result)

        clear_cache()
        middle = len(chunk) // 2
        return attempt(chunk[:middle], offset) + attempt(chunk[middle:], offset + middle)

    return attempt(samples, 0)


class SampleAttention:
    """Select one sample's unconditional and conditional heads from CFG order."""

    def __init__(self, store, index, count):
        self.store = store
        self.index = index
        self.count = count

    def get_average_attention(self):
        return {
            key: [item.reshape(2, self.count, -1, *item.shape[1:])[:, self.index]
                  .reshape(-1, *item.shape[1:]) for item in items]
            for key, items in self.store.get_average_attention().items()
        }


def refine(pipe, latent, embedding, original, text, initial_attention, controller,
           sample, timestep, step, active_steps, attention_res, scale, localization, enable_clip_guidance, trace_clip):
    import torch

    token = [sample.token_index]
    attention = dict(indices_to_alter=token, attention_res=attention_res,
                     smooth_attentions=True)
    step_size = max(.0001, .02 - .0001 * step)
    with torch.enable_grad():
        latent = latent.detach().clone().requires_grad_(True)
        embedding = embedding.detach().clone().requires_grad_(True)
        store = initial_attention
        for _ in range(pipe.cpu_refinement_iterations):
            loss_image = 0
            if enable_clip_guidance and step > .7 * active_steps:
                pixels = pipe.latent_process(pipe.decode_latents_new(latent))
                loss_image = clip_guidance(pipe.cpu_clip_loss, pixels, sample.detailed_prompt,
                                           latent, step, timestep, trace_clip)
            _, maps = pipe._aggregate_and_get_max_attention_per_token(
                attention_store=store, return_maps=True, **attention)
            maps = maps / maps.max()
            count = (maps >= maps.mean()).sum()
            if step == 0:
                localization[1] = count
            if 10 < count < 50:
                localization[0] = False
            loss_attention, _ = pipe._perform_att(
                latents=latent, text_embeddings=embedding, text_input=text,
                attention_store=controller, step_size=count / localization[1] * 20 * np.sqrt(scale),
                t=timestep, **attention)
            store = controller
            loss = .1 * loss_image + .5 * (step / active_steps) * loss_attention
            if loss != 0 or loss_attention != 0:
                latent = pipe._update_latent(latent, loss, step_size * 2)
            loss_prompt = loss + (1 - torch.nn.functional.cosine_similarity(embedding, original).mean())
            embedding = pipe._update_latent(embedding, loss_prompt, step_size)

        if step < 10 and localization[0]:
            latent = latent.detach().clone().requires_grad_(True)
            pipe.unet(latent, timestep, encoder_hidden_states=embedding[1:2])
            if step == 0 and loss_attention.item() > .95:
                _, latent, maxima = pipe._perform_iterative_refinement_step(
                    latents=latent, loss=loss_attention, threshold=.05,
                    text_embeddings=embedding, text_input=text,
                    attention_store=controller, step_size=20 * np.sqrt(scale / 10),
                    t=timestep, max_refinement_steps=5, **attention)
                loss_attention = pipe._compute_loss(maxima)
                if loss_attention != 0:
                    latent = pipe._update_latent(latent, loss_attention, 20 * np.sqrt(scale))
    return latent.detach(), embedding.detach()


def generate_batch(editor, samples, size, steps, fraction, trace, enable_clip_guidance, trace_clip):
    import torch
    from diffusers.utils.torch_utils import randn_tensor

    pipe = editor.pipeline
    device = pipe._execution_device
    count = len(samples)
    generators = [torch.Generator(device=device).manual_seed(sample.seed) for sample in samples]

    def record(name, tensor):
        if trace is not None:
            trace(name, list(tensor.shape))

    def encode(field):
        return pipe._encode_prompt([getattr(sample, field) for sample in samples], device, 1, True)

    def cfg_forward(latents, embeddings, timestep, scheduler):
        cfg = scheduler.scale_model_input(torch.cat((latents, latents)), timestep)
        record('unet_cfg', cfg)
        return pipe.unet(cfg, timestep, encoder_hidden_states=embeddings).sample

    def render_input(sample):
        guide = sample.image if sample.guide_image is None else sample.guide_image
        raster = Image.fromarray(guide).resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(raster).astype(np.float32) / 255 * 2 - 1

    with torch.no_grad():
        scheduler = type(pipe.scheduler).from_config(pipe.scheduler.config)
        scheduler.set_timesteps(steps, device=device)
        active = int(steps * fraction)
        timesteps = scheduler.timesteps[-active:]
        text, embeddings = encode('prompt')
        _, original = encode('detailed_prompt')
        _, normal = encode('normal_prompt')
        record('prompt_cfg', embeddings)
        sample_embeddings = []
        for i, sample in enumerate(samples):
            ids = [i, i + count]
            sample_embeddings.append(pipe._prompt_update(
                embeddings[ids], original[ids], normal[ids], [sample.token_index]))
        embeddings = torch.cat([torch.stack([value[c] for value in sample_embeddings])
                                for c in (0, 1)])

        image = torch.from_numpy(np.stack([render_input(sample) for sample in samples]))
        image = image.permute(0, 3, 1, 2).to(device=device, dtype=pipe.vae.dtype)
        record('vae_encode', image)
        distribution = pipe.vae.encode(image).latent_dist
        initial = (distribution.mean + distribution.std * randn_tensor(
            distribution.mean.shape, generator=generators, device=device,
            dtype=distribution.mean.dtype)) * .18215
        source = initial * scheduler.init_noise_sigma
        latent = initial * scheduler.init_noise_sigma
        del distribution, initial, image
        latent_size = (latent.shape[-1], latent.shape[-2])
        mask = torch.from_numpy(np.stack([
            np.asarray(Image.fromarray(sample.mask.astype(np.uint8)).resize(
                latent_size, Image.Resampling.NEAREST)) for sample in samples
        ])[:, None]).to(device=device, dtype=latent.dtype)
        record('latent_mask', mask)
        record('latent', latent)

        def noise(tensor):
            return randn_tensor(tensor.shape, generator=generators, device=device, dtype=tensor.dtype)

        latent = scheduler.add_noise(latent, noise(latent), timesteps[:1])
        localization = [[True, 100] for _ in samples]
        scales = np.linspace(1., .5, steps)
        batch_store = editor.attention_store()
        try:
            for step, timestep in enumerate(timesteps):
                editor.register_attention(pipe, batch_store)
                cfg_forward(latent, embeddings, timestep, scheduler)
                next_latents, next_embeddings = [], []
                for i, sample in enumerate(samples):
                    sample_store = editor.attention_store()
                    editor.register_attention(pipe, sample_store)
                    # Upstream reads input_ids[0] inside per-sample refinement.
                    sample_text = SimpleNamespace(input_ids=text.input_ids[i:i+1])
                    ids = [i, i + count]
                    value, prompt = refine(
                        pipe, latent[i:i+1], embeddings[ids], original[ids], sample_text,
                        SampleAttention(batch_store, i, count), sample_store, sample, timestep,
                        step, active, size // 32, scales[step], localization[i], enable_clip_guidance,
                        None if trace_clip is None else lambda event: trace_clip(i, event))
                    sample_store.reset()
                    next_latents.append(value)
                    next_embeddings.append(prompt)
                latent = torch.cat(next_latents)
                embeddings = torch.cat([torch.stack([value[c] for value in next_embeddings])
                                        for c in (0, 1)])
                batch_store.reset()
                editor.register_attention(pipe, batch_store)
                unconditioned, conditioned = cfg_forward(latent, embeddings, timestep, scheduler).chunk(2)
                prediction = unconditioned + 7.5 * (conditioned - unconditioned)
                record('scheduler_step', prediction)
                latent = scheduler.step(prediction, timestep, latent).prev_sample
                latent = latent * mask + scheduler.add_noise(source, noise(latent), timestep) * (1 - mask)
                batch_store.reset()
            record('vae_decode', latent)
            decoded = pipe.decode_latents_new(latent)
            record('decoded', decoded)
            if decoded.shape != (count, size, size, 3) or not torch.isfinite(decoded).all():
                raise ValueError('AnomalyAny returned invalid batched pixels')
            return pipe.numpy_to_pil(decoded.cpu().numpy())
        finally:
            editor.register_attention(pipe, editor.attention_store())
