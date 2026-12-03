"""CPU inference adapters for official VGGT and MASt3R checkouts."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from .types import Camera, Correspondence


def local_model(source: Path, weights: Path, package: str, *, allow_directory=False):
    if not (source / package).is_dir():
        raise FileNotFoundError(f"Official {package} checkout required: {source}")
    if not weights.is_file() and not (allow_directory and weights.is_dir()
                                       and (weights / "config.json").is_file()
                                       and (weights / "model.safetensors").is_file()):
        raise FileNotFoundError(f"Local {package} checkpoint required: {weights}")
    sys.path.insert(0, str(source.resolve()))


def resize(image, width, height):
    return np.asarray(Image.fromarray(image).resize((width, height), Image.Resampling.BICUBIC))


def resize_affine(original_hw, resized_hw, left=0, top=0):
    scale_y, scale_x = np.array(resized_hw) / np.array(original_hw)
    return np.array([[scale_x, 0, left + (scale_x - 1) / 2],
                     [0, scale_y, top + (scale_y - 1) / 2], [0, 0, 1]])


def validate_images(images, minimum=1):
    if len(images) < minimum:
        raise ValueError(f"Expected at least {minimum} RGB image(s)")
    for image in images:
        if (image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1
                or image.dtype != np.uint8):
            raise ValueError("Expected nonempty HxWx3 uint8 RGB images")


def restore_matches(matches, inputs, original_shapes):
    """Filter both model rasters, then invert resize/crop in pixel-center coordinates."""
    first, second = (np.asarray(xy, dtype=float) for xy in matches)
    if first.ndim != 2 or first.shape[1:] != (2,) or second.shape != first.shape:
        raise ValueError("MASt3R must return two equally sized Nx2 coordinate arrays")
    keep = np.ones(len(first), dtype=bool)
    output = []
    for xy, (view, affine), (height, width) in zip(
        (first, second), inputs, original_shapes, strict=True
    ):
        mh, mw = view["true_shape"][0]
        keep &= (np.isfinite(xy).all(axis=1) & (xy[:, 0] >= 3) & (xy[:, 0] < mw - 3)
                 & (xy[:, 1] >= 3) & (xy[:, 1] < mh - 3))
        original = (np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(affine).T)[:, :2]
        keep &= (np.isfinite(original).all(axis=1)
                 & (original[:, 0] >= 0) & (original[:, 0] <= width - 1)
                 & (original[:, 1] >= 0) & (original[:, 1] <= height - 1))
        output.append(original)
    return Correspondence(output[0][keep], output[1][keep])


class VGGTGeometry:
    def __init__(self, source, weights, size=518):
        import torch
        from accelerate import init_empty_weights

        if size < 28 or size % 14:
            raise ValueError("VGGT size must be a multiple of patch size 14")
        local_model(source, weights, "vggt")
        from vggt.models.vggt import VGGT
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        self.size = size
        self.decode_pose = pose_encoding_to_extri_intri
        # Keep constructor bookkeeping on CPU but allocate parameters on meta.
        # The mmap checkpoint then supplies storage without a second random 1B model.
        with init_empty_weights():
            self.model = VGGT().eval()
        state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        self.model.load_state_dict(state, strict=True, assign=True)

    def infer(self, images):
        import torch

        validate_images(images)
        rasters, transforms = [], []
        for image in images:
            height, width = image.shape[:2]
            scale = self.size / max(height, width)
            rh, rw = max(1, round(height * scale)), max(1, round(width * scale))
            left, top = (self.size - rw) // 2, (self.size - rh) // 2
            canvas = np.full((self.size, self.size, 3), 255, dtype=np.uint8)
            canvas[top:top + rh, left:left + rw] = resize(image, rw, rh)
            rasters.append(canvas)
            transforms.append(resize_affine((height, width), (rh, rw), left, top))
        pixels = torch.from_numpy(np.stack(rasters)).permute(0, 3, 1, 2).float() / 255
        with torch.inference_mode():
            output = self.model(pixels)
            extrinsic, intrinsic = self.decode_pose(output["pose_enc"], pixels.shape[-2:])
        cameras = []
        for index, (image, affine) in enumerate(zip(images, transforms, strict=True)):
            y, x = np.indices(image.shape[:2], dtype=np.float32)
            coordinates = [y * affine[1, 1] + affine[1, 2], x * affine[0, 0] + affine[0, 2]]
            depth = map_coordinates(output["depth"][0, index, ..., 0].numpy(), coordinates,
                                    order=1, mode="nearest")
            confidence = map_coordinates(output["depth_conf"][0, index].numpy(), coordinates,
                                         order=1, mode="nearest")
            cameras.append(Camera(extrinsic[0, index].numpy(),
                                  np.linalg.solve(affine, intrinsic[0, index].numpy()),
                                  depth, confidence))
        return cameras


class MASt3RMatching:
    def __init__(self, source, weights, size=512):
        if size < 32 or size % 16:
            raise ValueError("MASt3R size must be a multiple of patch size 16")
        local_model(source, weights, "mast3r", allow_directory=True)
        if not (source / "dust3r" / "croco" / "models" / "croco.py").is_file():
            raise FileNotFoundError("MASt3R requires git submodule update --init --recursive")
        from mast3r.model import AsymmetricMASt3R
        from mast3r.fast_nn import fast_reciprocal_NNs
        from dust3r.inference import inference

        self.size = size
        self.model = AsymmetricMASt3R.from_pretrained(
            str(weights.resolve()), local_files_only=True
        ).to("cpu").eval()
        self.inference = inference
        self.reciprocal = fast_reciprocal_NNs

    def _prepare(self, image, index):
        import torch

        height, width = image.shape[:2]
        scale = self.size / max(height, width)
        rh, rw = max(16, round(height * scale)), max(16, round(width * scale))
        # Center-crop the resized image to patch boundaries as in DUSt3R.
        mh, mw = rh // 16 * 16, rw // 16 * 16
        if mh == mw == self.size:
            mh = max(16, round(0.75 * mh / 16) * 16)
        left, top = (rw - mw) // 2, (rh - mh) // 2
        cropped = resize(image, rw, rh)[top:top + mh, left:left + mw].copy()
        pixels = torch.from_numpy(cropped).permute(2, 0, 1).float() / 127.5 - 1
        return (
            {"img": pixels[None], "true_shape": np.int32([[mh, mw]]),
             "idx": index, "instance": str(index)},
            resize_affine((height, width), (rh, rw), -left, -top),
        )

    def match(self, first, second):
        validate_images([first, second], minimum=2)
        inputs = [self._prepare(image, i) for i, image in enumerate((first, second))]
        self.last_preprocessing = [
            {"original_hw": list(image.shape[:2]), "model_hw": view["true_shape"][0].tolist(),
             "original_to_model": affine.tolist()}
            for image, (view, affine) in zip((first, second), inputs, strict=True)
        ]
        result = self.inference([tuple(view for view, _ in inputs)], self.model, "cpu",
                                batch_size=1, verbose=False)
        desc1 = result["pred1"]["desc"][0].detach()
        desc2 = result["pred2"]["desc"][0].detach()
        matches = self.reciprocal(desc1, desc2, subsample_or_initxy1=8, device="cpu",
                                  dist="dot", block_size=1024)
        return restore_matches(matches, inputs, [first.shape[:2], second.shape[:2]])
