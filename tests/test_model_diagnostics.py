"""Contract tests use explicit fake backends; they do not claim real inference."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from fiveview import __main__ as cli
from fiveview.anomalyany_cpu import validate_edit_input
from fiveview.diagnostics import validate_cameras
from fiveview.geometry import mock_cameras, reproject
from fiveview.models import MASt3RMatching, VGGTGeometry, resize_affine, restore_matches
from fiveview.types import Correspondence


class FakeGeometry:
    def __init__(self, *args):
        pass

    def infer(self, images):
        return mock_cameras(images)


class FakeMatching:
    def __init__(self, *args):
        self.last_preprocessing = [{"fixture": True}, {"fixture": True}]

    def match(self, first, second):
        xy = np.array([[20., 20.], [30., 30.]])
        return Correspondence(xy, xy + [second.shape[1] // 35, 0])


class FakeAppearance:
    def __init__(self, *args, **kwargs):
        pass

    def edit(self, image, mask, **kwargs):
        out = image.copy()
        out[mask] = 200
        return out


class ModelDiagnosticTests(unittest.TestCase):
    def invoke(self, arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch("sys.argv", ["fiveview", *map(str, arguments)]), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            status = cli.main()
        return status, json.loads(stdout.getvalue()) if status == 0 else stderr.getvalue()

    def inputs(self, root):
        paths = [root / "second.png", root / "first.png"]
        for index, path in enumerate(paths):
            Image.new("RGB", (96, 80), color=30 + index).save(path)
        checkpoint = root / "fixture-checkpoint"
        checkpoint.write_bytes(b"not-model-weights")
        return paths, checkpoint

    def test_geometry_cli_order_and_saved_world_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths, checkpoint = self.inputs(root)
            output = root / "geometry"
            with patch.object(cli, "VGGTGeometry", FakeGeometry):
                status, report = self.invoke([
                    "probe", "--model", "vggt", "--source", root, "--weights", checkpoint,
                    "--output", output, "--images", *paths,
                ])
            self.assertEqual(status, 0, report)
            self.assertEqual(report["views"], ["C1", "C2"])
            self.assertEqual([v["image"] for v in report["inputs"]], list(map(str, paths)))
            self.assertIsNone(report["source_id"])
            saved = json.loads((output / "probe.json").read_text())
            self.assertEqual(saved, report)
            cameras = mock_cameras([np.zeros((80, 96, 3), np.uint8)] * 2)
            with np.load(output / "C2-geometry.npz", allow_pickle=False) as data:
                self.assertEqual(data["world_points"].shape, (80, 96, 3))
                uv, z = reproject(cameras[1], data["world_points"].reshape(-1, 3))
                y, x = np.indices((80, 96))
                np.testing.assert_allclose(uv, np.c_[x.ravel(), y.ravel()])
                np.testing.assert_allclose(z.reshape(80, 96), data["depth"])
            with patch.object(cli, "VGGTGeometry") as loader:
                status, error = self.invoke([
                    "probe", "--model", "vggt", "--output", output, "--images", *paths,
                ])
                self.assertEqual(status, 2)
                self.assertIn("already exists", error)
                loader.assert_not_called()

    def test_matching_and_registration_cli_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths, checkpoint = self.inputs(root)
            with patch.object(cli, "MASt3RMatching", FakeMatching), \
                    patch.object(cli, "VGGTGeometry", FakeGeometry):
                for command in ("probe", "register"):
                    output = root / command
                    arguments = [command, "--output", output, "--images", *paths]
                    if command == "probe":
                        arguments += ["--model", "mast3r", "--source", root, "--weights", checkpoint]
                    else:
                        for model in ("vggt", "mast3r"):
                            arguments += [f"--{model}-source", root, f"--{model}-weights", checkpoint]
                        arguments += ["--min-matches", 2]
                    status, report = self.invoke(arguments)
                    self.assertEqual(status, 0, report)
                    pair = report["artifacts"]["pairs"][0]
                    self.assertEqual((pair["first_view"], pair["second_view"]), ("C1", "C2"))
                    with np.load(output / pair["file"], allow_pickle=False) as data:
                        self.assertEqual(data["first_xy"].shape, (2, 2))
                    if command == "register":
                        self.assertTrue(report["results"]["C2"]["passes_diagnostic_thresholds"])

    def test_real_resize_crop_and_filtered_coordinate_roundtrip(self):
        # Exercise the actual MASt3R preprocessor without allocating its network.
        matcher = MASt3RMatching.__new__(MASt3RMatching)
        matcher.size = 512
        shapes = [(301, 503), (503, 301), (511, 511)]
        for shape in shapes:
            image = np.zeros((*shape, 3), np.uint8)
            view, affine = matcher._prepare(image, 0)
            mh, mw = view["true_shape"][0]
            self.assertEqual(tuple(view["img"].shape), (1, 3, mh, mw))
            model_xy = np.array([[mw / 2, mh / 2], [0, 0], [mw - 2, mh - 2], [np.nan, 5]])
            with np.errstate(invalid="ignore"):
                restored = restore_matches((model_xy, model_xy), [(view, affine)] * 2, [shape] * 2)
            self.assertEqual(restored.first_xy.shape, (1, 2))
            point = np.r_[restored.first_xy[0], 1]
            np.testing.assert_allclose((affine @ point)[:2], model_xy[0])
        affine = resize_affine((100, 200), (50, 100), -5, -3)
        np.testing.assert_allclose(affine @ [10, 6, 1], [-0.25, -0.25, 1])
        with self.assertRaisesRegex(ValueError, "equally sized"):
            restore_matches((np.zeros((2, 2)), np.zeros((1, 2))), [], [])

    def test_appearance_cli_single_view_and_early_mask_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths, checkpoint = self.inputs(root)
            mask = np.zeros((80, 96), np.uint8)
            mask[24:48, 24:48] = 255
            mask_path = root / "mask.png"
            Image.fromarray(mask).save(mask_path)
            output = root / "appearance"
            arguments = ["probe", "--model", "anomalyany", "--source", root,
                         "--weights", checkpoint, "--clip-weights", checkpoint,
                         "--mask", mask_path, "--token-index", 5, "--size", 64,
                         "--output", output, "--images", paths[0]]
            with patch.object(cli, "AnomalyAnyCPU", FakeAppearance):
                status, report = self.invoke(arguments)
            self.assertEqual(status, 0, report)
            self.assertEqual(report["views"], ["C1"])
            self.assertFalse(report["eligible_for_final_dataset"])
            with Image.open(output / "image.png") as raster:
                generated = np.asarray(raster)
            with Image.open(paths[0]) as raster:
                original = np.asarray(raster)
            np.testing.assert_array_equal(generated[mask == 0], original[mask == 0])
            # Remove --output's existing destination from this separate failing run.
            arguments[arguments.index("--output") + 1] = root / "invalid"
            Image.new("L", (96, 80)).save(mask_path)
            with patch.object(cli, "AnomalyAnyCPU") as loader:
                status, error = self.invoke(arguments)
                self.assertEqual(status, 2)
                self.assertIn("nonempty", error)
                loader.assert_not_called()

    def test_invalid_inputs_before_weight_loading(self):
        with self.assertRaisesRegex(ValueError, "patch size 14"):
            VGGTGeometry(Path("missing"), Path("missing"), 225)
        with self.assertRaisesRegex(ValueError, "patch size 16"):
            MASt3RMatching(Path("missing"), Path("missing"), 513)
        image = np.zeros((128, 128, 3), np.uint8)
        mask = np.zeros((128, 128), bool)
        mask[0, 0] = True
        with self.assertRaisesRegex(ValueError, "disappears"):
            validate_edit_input(image, mask, 64, 8, 0.5)
        with self.assertRaisesRegex(ValueError, "at least one"):
            validate_edit_input(image, mask, 64, 2, 0.1)
        cameras = mock_cameras([image])
        cameras[0].depth[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid camera"):
            validate_cameras(cameras, [image])

    def test_native_region_validates_the_crop_not_the_downscaled_full_image(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image_path = root / "source.png"
            Image.new("RGB", (1024, 1024), 30).save(image_path)
            mask = np.zeros((1024, 1024), np.uint8)
            mask[500:524, 500:524] = 255
            mask_path = root / "mask.png"
            Image.fromarray(mask).save(mask_path)
            checkpoint = root / "fixture-checkpoint"
            checkpoint.write_bytes(b"not-model-weights")
            # A 24px guide disappears when the full image is reduced to an 8x8 latent.
            # It survives in the 64x64 native crop, which is the actual model input.
            with patch.object(cli, "AnomalyAnyCPU", FakeAppearance):
                status, report = self.invoke([
                    "probe", "--model", "anomalyany", "--source", root,
                    "--weights", checkpoint, "--clip-weights", checkpoint,
                    "--mask", mask_path, "--token-index", 5, "--size", 64,
                    "--native-region", "--output", root / "result", "--images", image_path,
                ])
            self.assertEqual(status, 0, report)
            self.assertEqual(report["region_xyxy"], [480, 480, 544, 544])
            self.assertFalse(report["rgb_resampled"])


if __name__ == "__main__":
    unittest.main()
