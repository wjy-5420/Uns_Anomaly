"""Portable, original-pixel artifacts for the real model diagnostic commands."""
import os
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import numpy as np

from .geometry import backproject
from .output import write_json


def model_identity(source, weights):
    revision = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=False)

    def digest(path):
        with path.open("rb") as checkpoint:
            return hashlib.file_digest(checkpoint, "sha256").hexdigest()

    identity = {"revision": revision.stdout.strip() or None}
    if weights.is_dir():
        identity["checkpoint_files_sha256"] = {
            path.relative_to(weights).as_posix(): digest(path)
            for path in sorted(weights.rglob("*"))
            if path.is_file() and ".cache" not in path.relative_to(weights).parts
        }
    else:
        identity["weights_sha256"] = digest(weights)
    return identity


def validate_cameras(cameras, images):
    if len(cameras) != len(images):
        raise ValueError("VGGT camera count must match the ordered input images")
    for camera, image in zip(cameras, images, strict=True):
        if (camera.extrinsic.shape != (3, 4) or camera.intrinsic.shape != (3, 3)
                or camera.depth.shape != image.shape[:2]
                or camera.confidence.shape != image.shape[:2]
                or (camera.depth <= 0).any()
                or not all(np.isfinite(a).all() for a in (
                    camera.extrinsic, camera.intrinsic, camera.depth, camera.confidence))
                or abs(np.linalg.det(camera.intrinsic)) < 1e-12
                or abs(np.linalg.det(camera.extrinsic[:, :3])) < 1e-12):
            raise ValueError("VGGT produced invalid camera/depth output")


def save_diagnostic(destination: Path, report, *, cameras=(), pairs=()):
    """Publish a complete artifact directory; never overwrite an earlier run."""
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    artifacts = {"geometry": [], "pairs": []}
    with TemporaryDirectory(prefix=".fiveview-probe-", dir=destination.parent) as temp:
        staging = Path(temp) / "result"
        staging.mkdir()
        for view, camera in zip(report["views"], cameras):
            height, width = camera.depth.shape
            y, x = np.indices((height, width))
            world = backproject(camera, np.c_[x.ravel(), y.ravel()], camera.depth.ravel())
            filename = f"{view}-geometry.npz"
            np.savez_compressed(staging / filename, extrinsic=camera.extrinsic,
                                intrinsic=camera.intrinsic, depth=camera.depth,
                                confidence=camera.confidence,
                                world_points=world.reshape(height, width, 3).astype(np.float32))
            artifacts["geometry"].append({"view": view, "file": filename})
        for target_view, matches, preprocessing in pairs:
            anchor = report.get('anchor_view', 'C1')
            filename = f"{anchor}-{target_view}-matches.npz"
            np.savez_compressed(staging / filename, first_xy=matches.first_xy,
                                second_xy=matches.second_xy)
            artifacts["pairs"].append({"first_view": anchor, "second_view": target_view,
                                        "file": filename, "preprocessing": preprocessing})
        report.update(output=str(destination), artifacts=artifacts,
                      coordinates="original raster pixel centers; x right, y down")
        if cameras:
            report.update(camera_convention="OpenCV world-to-camera [R|t], positive camera z",
                          world_points_method="backproject original-resolution depth, not VGGT point head",
                          world_scale="model scale; not calibrated physical units")
        write_json(staging / "probe.json", report)
        os.rename(staging, destination)
