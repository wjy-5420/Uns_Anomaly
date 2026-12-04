"""Local compatibility layer for the pinned AnomalyAny guided pipeline."""

import importlib.util
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

REVISION = "585198d594582f41442a779dd2f91288066092e7"
MODULE = "_fiveview_anomalyany_upstream"

# Adapt the pinned source at load time so that the official checkout stays intact.
REPLACEMENTS = (
    ("    init_image = init_image.resize((width, height), resample=Image.Resampling.LANCZOS)",
     "    if init_image.size != (width, height):\n"
     "        init_image = init_image.resize((width, height), resample=Image.Resampling.LANCZOS)"),
    ("            clip_loss=None", "            clip_loss=None, enable_clip_guidance=True, trace_clip=None"),
    ("if i > 0.7*(num_inference_steps-t_start):",
     "if enable_clip_guidance and i > 0.7*(num_inference_steps-t_start):"),
    ("loss_img = clip_loss.global_clip_loss(img_tensor, prompt_original)",
     "loss_img = _clip_guidance(clip_loss, img_tensor, prompt_original, latents, i, t, trace_clip)"),
    ("    with autocast(device):", "    with torch.autocast(device.type, enabled=False):"),
    ("init_image = init_image.to(device)", "init_image = init_image.to(device=device, dtype=vae.dtype)"),
    ("def read_mask(mask_path: str, dest_size=(64, 64)):",
     "def read_mask(mask_path: str, dest_size, device, dtype):"),
    ("torch.from_numpy(mask).half().to('cuda')", "torch.from_numpy(mask).to(device=device, dtype=dtype)"),
    (".cuda()\n                input = F.pad", ".to(device=image.device, dtype=image.dtype)\n                input = F.pad"),
    ('device = "cuda" if torch.cuda.is_available() else "cpu"', "device = self._execution_device"),
    ("from clip_loss import CLIPLoss", "from _fiveview_anomalyany_clip_loss import CLIPLoss"),
    ("        model.zero_grad()", "        if self.cpu_release_text_encoder:\n            self.text_encoder.to('meta')"),
    ('height, "cuda", generator)', "height, device, generator)"),
    ("latent_mask, org_mask = read_mask(mask_image)",
     "latent_mask, org_mask = read_mask(mask_image, (latents.shape[-1], latents.shape[-2]), device, latents.dtype)"),
    ("torch.randn(latents.shape, generator=generator, device='cuda')",
     "randn_tensor(latents.shape, generator=generator, device=device, dtype=latents.dtype)"),
    ("torch.tensor([self.scheduler.timesteps[t_start]], device='cuda')).to(\n                'cuda')",
     "self.scheduler.timesteps[t_start:t_start+1].to(device))"),
    ("torch.randn_like(latents)", "randn_tensor(latents.shape, generator=generator, device=device, dtype=latents.dtype)"),
    ("for q in range(10):", "for q in range(self.cpu_refinement_iterations):"),
    ("self.progress_bar(total=num_inference_steps)", "self.progress_bar(total=len(timesteps))"),
    ("image, has_nsfw_concept = self.run_safety_checker(image, device, prompt_embeds.dtype)",
     "image, has_nsfw_concept = self.run_safety_checker(image.detach().cpu().numpy(), device, prompt_embeds.dtype)"),
    ("self.numpy_to_pil(image.detach().cpu().numpy())", "self.numpy_to_pil(image)"),
    ("return new_image, image", "return new_image, torch.from_numpy(image)"),
)


def native_region(mask, size):
    """Return a square crop in original pixels that contains the entire guide."""
    height, width = mask.shape
    if size < 64 or size % 64 or size > min(height, width):
        raise ValueError("Native region size must be a multiple of 64 and fit inside the source")
    y, x = np.nonzero(mask)
    if not len(x) or max(int(np.ptp(x)), int(np.ptp(y))) >= size:
        raise ValueError("Nonempty guide must fit entirely inside the native region")
    left = min(max((int(x.min()) + int(x.max()) + 1 - size) // 2, 0), width - size)
    top = min(max((int(y.min()) + int(y.max()) + 1 - size) // 2, 0), height - size)
    return left, top, left + size, top + size


def load_official(source: Path):
    git = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                         check=False, capture_output=True, text=True)
    if git.returncode:
        raise ValueError(f"AnomalyAny source must be a local Git checkout: {source}")
    revision = git.stdout.strip()
    if revision != REVISION:
        raise ValueError(f"AnomalyAny CPU compatibility requires upstream revision {REVISION}")
    path = source / "clip_pipeline_attend_and_excite.py"
    code = path.read_text(encoding="utf-8")
    clip_start = code.index('        model, preprocess = clip.load("ViT-L/14"')
    clip_end = code.index("        # 0. Default height", clip_start)
    code = code[:clip_start] + "        clip_loss = self.cpu_clip_loss\n\n" + code[clip_end:]
    for old, new in REPLACEMENTS:
        if code.count(old) != 1:
            raise ValueError(f"Pinned AnomalyAny source differs at {old!r}")
        code = code.replace(old, new)
    code = "\n".join(line for line in code.splitlines()
                     if line.strip() != "torch.cuda.empty_cache()")
    spec = importlib.util.spec_from_file_location(MODULE, path)
    module = importlib.util.module_from_spec(spec)
    module._clip_guidance = clip_guidance
    sys.modules[MODULE] = module
    sys.path.insert(0, str(source.resolve()))
    try:
        loss_path = source / "clip_loss.py"
        loss_code = loss_path.read_text(encoding="utf-8")
        start = loss_code.index('        self.model_cnn, preprocess_cnn = clip.load("RN50"')
        end = loss_code.index("        self.texture_loss", start)
        # The guided pipeline disables texture loss, so its RN50 is unused.
        loss_code = (loss_code[:start] + "        if self.lambda_texture:\n"
                     + "".join("    " + line if line.strip() else line
                               for line in loss_code[start:end].splitlines(keepends=True))
                     + loss_code[end:])
        loss_spec = importlib.util.spec_from_file_location("_fiveview_anomalyany_clip_loss", loss_path)
        loss_module = importlib.util.module_from_spec(loss_spec)
        sys.modules[loss_spec.name] = loss_module
        exec(compile(loss_code, str(loss_path), "exec"), loss_module.__dict__)
        exec(compile(code, str(path), "exec"), module.__dict__)
    finally:
        sys.path.pop(0)
    return module


def clip_guidance(model, pixels, prompt, latent, step, timestep, trace):
    """Evaluate the official loss and optionally measure its own latent gradient."""
    loss = model.global_clip_loss(pixels, prompt)
    if trace is not None:
        import torch

        gradient, = torch.autograd.grad(loss, latent, retain_graph=True)
        # Upstream multiplies CLIP loss by 0.1 and latent LR by 2.
        update = gradient.detach().float().norm() * (.2 * max(.0001, .02 - .0001 * step))
        trace(dict(step=step, timestep=int(timestep), loss=float(loss.detach()),
                   latent_update_l2=float(update)))
    return loss


def needs_clip_loss(steps, edit_fraction):
    active_steps = int(steps * edit_fraction)
    return active_steps - 1 > 0.7 * active_steps


def validate_edit_input(image, mask, size, steps, edit_fraction, guide_image=None):
    """Validate before allocating SD/CLIP models, including latent mask support."""
    if size < 64 or size % 64 or steps < 2:
        raise ValueError("Inference size must be a multiple of 64 and steps must be at least 2")
    if not 0 < edit_fraction <= 1 or int(steps * edit_fraction) < 1:
        raise ValueError("Edit fraction must select at least one denoising step")
    if (image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8
            or image.shape[:2] != mask.shape or mask.dtype != bool or not mask.any()):
        raise ValueError("Expected uint8 RGB and a nonempty Boolean mask in original coordinates")
    if guide_image is not None and (
        guide_image.shape != image.shape or guide_image.dtype != image.dtype
        or np.any(guide_image[~mask] != image[~mask])
    ):
        raise ValueError("Appearance guide must match the source RGB outside the mask")
    guidance_mask = Image.fromarray(mask.astype(np.uint8) * 255)
    if not np.asarray(guidance_mask.resize((size // 8, size // 8), Image.Resampling.NEAREST)).any():
        raise ValueError("Mask disappears at the selected latent resolution")


class AnomalyAnyCPU:
    def __init__(self, source, weights, clip_weights, *, variant=None, iterations=10,
                 use_clip_loss=True, release_text_encoder=True, device="cpu", clip_dtype=None,
                 clip_checkpoint=False):
        if iterations < 1:
            raise ValueError("Provide at least one refinement iteration")
        if not weights.is_dir():
            raise FileNotFoundError(f"Local Stable Diffusion 1.5 Diffusers directory required: {weights}")
        if not clip_weights.is_file():
            raise FileNotFoundError(f"Local OpenAI CLIP ViT-L/14 checkpoint required: {clip_weights}")
        import clip
        import torch
        from diffusers import DDIMScheduler, StableDiffusionPipeline

        self.device = torch.device(device)
        upstream = load_official(source)
        clip_loss = None
        if use_clip_loss:
            clip_model, preprocess = clip.load(str(clip_weights), device=self.device)
            if clip_dtype is not None:
                clip_model.to(dtype=clip_dtype)
                # OpenAI CLIP's LayerNorm casts its input to float32 internally.
                for module in clip_model.modules():
                    if isinstance(module, torch.nn.LayerNorm):
                        module.float()
            clip_model.eval().requires_grad_(False)
            if clip_checkpoint:
                from functools import partial
                from torch.utils.checkpoint import checkpoint_sequential

                transformer = clip_model.visual.transformer
                blocks = transformer.resblocks
                transformer.forward = partial(checkpoint_sequential, blocks, len(blocks),
                                              use_reentrant=False)
            clip_loss = upstream.CLIPLoss(
                self.device, lambda_direction=1.0, lambda_patch=0.0,
                lambda_global=0.0, lambda_manifold=0.0, lambda_texture=0.0,
                clip_model=clip_model, clip_processor=preprocess,
            )
        base = StableDiffusionPipeline.from_pretrained(
            weights, torch_dtype=torch.float32, variant=variant, local_files_only=True,
            use_safetensors=True, low_cpu_mem_usage=True,
            safety_checker=None, requires_safety_checker=False,
        )
        # DDIM keeps exactly the requested number of denoising steps.
        components = base.components
        components["scheduler"] = DDIMScheduler.from_config(base.scheduler.config)
        self.pipeline = upstream.RelationalAttendAndExcitePipeline(
            **components, requires_safety_checker=False,
        ).to(self.device)
        self.pipeline.cpu_clip_loss = clip_loss
        for module in (self.pipeline.unet, self.pipeline.vae, self.pipeline.text_encoder):
            module.eval().requires_grad_(False)
        self.pipeline.cpu_refinement_iterations = iterations
        self.pipeline.cpu_release_text_encoder = release_text_encoder
        self.release_text_encoder = release_text_encoder
        self.used = False
        from utils.ptp_utils import AttentionStore, register_attention_control

        self.attention_store = AttentionStore
        self.register_attention = register_attention_control

    def edit(self, image, mask, *, prompt, normal_prompt, detailed_prompt, token_index,
             size, steps, seed, edit_fraction=0.5, guide_image=None,
             enable_clip_guidance=True, trace_clip=None):
        import torch

        validate_edit_input(image, mask, size, steps, edit_fraction, guide_image)
        if (enable_clip_guidance and needs_clip_loss(steps, edit_fraction)
                and self.pipeline.cpu_clip_loss is None):
            raise ValueError("The selected schedule requires CLIP image guidance")
        ids = self.pipeline.tokenizer(prompt)["input_ids"]
        if not 0 < token_index < min(len(ids) - 1, self.pipeline.tokenizer.model_max_length - 1):
            raise ValueError("Token index must point to a prompt token before EOS")
        guidance_mask = Image.fromarray(mask.astype(np.uint8) * 255)
        if self.used and self.release_text_encoder:
            raise RuntimeError("Create a new AnomalyAny CPU probe for each image")
        # Single probes release the encoder; independent-view previews retain it for reuse.
        self.used = True
        controller = self.attention_store()
        self.register_attention(self.pipeline, controller)
        images, decoded = self.pipeline(
            prompt=[prompt], attention_store=controller, indices_to_alter=[token_index],
            normal_prompt=normal_prompt, detailed_prompt=detailed_prompt,
            init_image=Image.fromarray(image if guide_image is None else guide_image),
            mask_image=guidance_mask,
            width=size, height=size, attention_res=size // 32,
            generator=torch.Generator(device=self.device).manual_seed(seed),
            num_inference_steps=steps, init_image_guidance_scale=edit_fraction,
            enable_clip_guidance=enable_clip_guidance, trace_clip=trace_clip,
        )
        if not torch.isfinite(decoded).all() or decoded.shape != (1, size, size, 3):
            raise ValueError("AnomalyAny returned invalid pixels")
        return composite_edit(image, mask, images[0])

    def edit_batch(self, samples, *, size, steps, edit_fraction=0.5, trace=None,
                   enable_clip_guidance=True, trace_clip=None):
        """Edit independent inputs in order with shared-size tensor denoising."""
        from .anomalyany_batch import generate_batch

        samples = tuple(samples)
        if not samples:
            raise ValueError("Provide at least one edit sample")
        if self.release_text_encoder:
            raise ValueError("Batch execution requires retaining the text encoder")
        if (enable_clip_guidance and needs_clip_loss(steps, edit_fraction)
                and self.pipeline.cpu_clip_loss is None):
            raise ValueError("The selected schedule requires CLIP image guidance")
        for sample in samples:
            validate_edit_input(sample.image, sample.mask, size, steps, edit_fraction,
                                sample.guide_image)
            ids = self.pipeline.tokenizer(sample.prompt)["input_ids"]
            if not 0 < sample.token_index < min(len(ids) - 1, self.pipeline.tokenizer.model_max_length - 1):
                raise ValueError("Token index must point to a prompt token before EOS")
        images = generate_batch(self, samples, size, steps, edit_fraction, trace,
                                enable_clip_guidance, trace_clip)
        return [composite_edit(sample.image, sample.mask, generated)
                for sample, generated in zip(samples, images, strict=True)]

    def edit_batch_with_retry(self, samples, *, observe_attempt=None, trace_clip=None, **options):
        """Split on a typed CUDA OOM. Each attempt starts with the original seeds."""
        import gc
        import torch
        from .anomalyany_batch import split_on_cuda_oom

        def run(chunk, offset):
            callback = None if trace_clip is None else lambda i, event: trace_clip(offset + i, event)
            return self.edit_batch(chunk, trace_clip=callback, **options)

        def clear_cache():
            gc.collect()
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

        samples = tuple(samples)
        if self.device.type != 'cuda':
            return run(samples, 0)
        return split_on_cuda_oom(samples, run, clear_cache, observe_attempt)


def composite_edit(image, mask, generated):
    if generated.size != (image.shape[1], image.shape[0]):
        generated = generated.resize((image.shape[1], image.shape[0]), Image.Resampling.BICUBIC)
    edited = image.copy()
    edited[mask] = np.asarray(generated)[mask]
    return edited
