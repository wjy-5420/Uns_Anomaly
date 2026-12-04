"""Visibility and shared geometry gates for single- and two-camera defects."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from fiveview.shared_patch import ViewState, defect_layers
from fiveview.types import Camera, VIEWS
from fiveview.viewpoint import fit_surface, project_patch, transport_layers
from scripts.viewpoint_transfer import generate, read_rgb, verified_inputs


def camera(z=2., shift=0., rotation=None):
    k = np.array([[100., 0., 48.], [0., 100., 48.], [0., 0., 1.]])
    r = np.eye(3) if rotation is None else rotation
    return Camera(np.c_[r, [shift, 0., 0.]], k, np.full((96, 96), z), np.full((96, 96), 2.))


class ViewpointTest(unittest.TestCase):
    def setUp(self):
        self.anchor = camera()
        self.roi = np.ones((96, 96), dtype=bool)
        self.mask = np.zeros_like(self.roi)
        self.mask[46:51, 37:60] = True
        self.surface = fit_surface(self.anchor, self.roi, [48, 48], 24)

    def project(self, target, registered=True, locally_matched=True, roi=None):
        return project_patch(self.anchor, target, self.surface, self.mask,
                             self.roi if roi is None else roi, registered=registered,
                             locally_matched=locally_matched)

    def test_single_and_two_visible_camera_cases(self):
        target_only = [camera(1.3), camera(1.2), camera(1.4), camera(1.6)]
        target_two = [camera(1.3), camera(2., .2), camera(1.4), camera(1.6)]
        for expected, cameras in [(1, target_only), (2, target_two)]:
            with self.subTest(expected=expected):
                results = [self.project(target, locally_matched=target.depth[0, 0] == 2.) for target in cameras]
                self.assertEqual(1 + sum(r["state"] == ViewState.VISIBLE_REGISTERED for _, r in results), expected)
                self.assertEqual(sum(r["state"] == ViewState.OCCLUDED_VERIFIED for _, r in results), 5 - expected)
                for mapping, row in results:
                    self.assertEqual(bool((mapping[..., 0] >= 0).any()), row["state"] == ViewState.VISIBLE_REGISTERED)
        _, visible = self.project(target_two[1])
        np.testing.assert_allclose(visible["center_xy"], [58., 48.])
        self.assertEqual(visible["area_px"], int(self.mask.sum()))
        self.assertEqual(visible["roi_intrusion_px"], 0)

    def test_unregistered_is_unknown_even_with_foreground_depth(self):
        mapping, row = self.project(camera(1.3), registered=False, locally_matched=False)
        self.assertEqual(row["state"], ViewState.VISIBILITY_UNKNOWN)
        self.assertEqual(row["occluded_samples"], self.mask.sum())
        self.assertFalse((mapping >= 0).any())
        _, row = self.project(camera(), registered=False)
        self.assertEqual(row["state"], ViewState.VISIBLE_REGISTRATION_FAILED)

    def test_inconsistent_roi_and_out_of_frame(self):
        mapping, blocked = self.project(camera(2., .2), roi=self.mask)
        self.assertEqual(blocked["state"], ViewState.VISIBLE_REGISTRATION_FAILED)
        self.assertGreater(blocked["roi_intrusion_px"], 0)
        self.assertFalse((mapping >= 0).any())
        _, outside = self.project(camera(2., 4.))
        self.assertEqual(outside["state"], ViewState.OUT_OF_VIEW_VERIFIED)
        _, partially_outside = self.project(camera(1.3, .92))
        self.assertEqual(partially_outside["state"], ViewState.OCCLUDED_VERIFIED)
        self.assertGreater(partially_outside["out_of_view_samples"], 0)
        self.assertGreater(partially_outside["occluded_samples"], 0)

    def test_rotating_camera_rotates_visible_residual(self):
        rotation, _ = cv2.Rodrigues(np.array([0., 0., np.pi / 4]))
        mapping, row = self.project(camera(rotation=rotation))
        self.assertEqual(row["state"], ViewState.VISIBLE_REGISTERED)
        self.assertAlmostEqual(row["angle_deg"], 45., delta=3.)
        source = np.full((96, 96, 3), 100, np.uint8)
        target = np.full_like(source, 135)
        anchor = source.copy()
        anchor[self.mask] = [80, 70, 60]
        rendered = transport_layers(source, defect_layers(source, anchor, self.mask), target, mapping)
        support = mapping[..., 0] >= 0
        self.assertTrue((rendered[support] != target[support]).any())
        np.testing.assert_array_equal(rendered[~support], target[~support])

    def test_curved_patch_uses_dense_depth(self):
        y, x = np.indices(self.roi.shape)
        depth = 2. + ((x - 48) ** 2 + (y - 48) ** 2) * .001
        curve = Camera(self.anchor.extrinsic, self.anchor.intrinsic, depth, self.anchor.confidence)
        surface = fit_surface(curve, self.roi, [48, 48], 24)
        self.assertEqual(surface.kind, "dense_depth")
        mapping, row = project_patch(curve, curve, surface, self.mask, self.roi,
                                     registered=True, locally_matched=True)
        self.assertEqual(row["state"], ViewState.VISIBLE_REGISTERED)
        np.testing.assert_array_equal(mapping[..., 0] >= 0, self.mask)

    def test_oblique_camera_foreshortens_the_shared_patch(self):
        rotation, _ = cv2.Rodrigues(np.array([0., np.deg2rad(40), 0.]))
        center = np.array([0., 0., 2.])
        translation = center - rotation @ center
        normal = rotation[:, 2]
        y, x = np.indices(self.roi.shape)
        rays = np.stack(((x - 48.) / 100, (y - 48.) / 100, np.ones_like(x)), axis=-1)
        depth = (normal @ center) / (rays @ normal)
        target = Camera(np.c_[rotation, translation], self.anchor.intrinsic, depth, self.anchor.confidence)
        _, row = self.project(target)
        self.assertEqual(row["state"], ViewState.VISIBLE_REGISTERED)
        self.assertLess(row["length_px"], 22.)
        self.assertLess(row["area_ratio"], .95)
        self.assertLess(row["cycle_p90_px"], 1.)

    def test_failed_geometry_rejects_generation_even_with_review_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "manifest.json").write_text(json.dumps({"status": "blocked", "stages": {"P5": "failed"}}))
            review = root / "review.json"
            review.write_text("{}")
            with self.assertRaisesRegex(ValueError, "P0–P5"):
                verified_inputs(SimpleNamespace(geometry=root, review=review))

    def test_direct_workflow_edits_anchor_once_and_preserves_invisible_rasters(self):
        for visible in range(1, 6):
            with self.subTest(visible=visible), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "manifest.json").write_text("{}")
                images = [np.full((96, 96, 3), 120 + i * 5, np.uint8) for i in range(5)]
                maps = []
                states = []
                for i in range(5):
                    depth = 2. if i < visible else 1.3
                    mapping, row = self.project(camera(depth, .1 * i))
                    maps.append(mapping)
                    states.append({"view": VIEWS[i], "state": row["state"]})
                report = {"anchor_view": "C1", "source_id": "fixture/OK/S0001/0",
                          "defect_code": "HS", "views": states}
                product = SimpleNamespace(item="fixture", source_id=report["source_id"])
                inputs = (report, product, images, [self.roi] * 5, maps)
                args = SimpleNamespace(data=root / "dataset", geometry=root, review=None,
                                       models=root, output=root, seed=42, refine=False)

                def fake_edit(editor, source, mask, *_):
                    edited = source.copy()
                    edited[mask] -= 30
                    return edited

                with (patch("scripts.viewpoint_transfer.verified_inputs", return_value=inputs),
                      patch("scripts.viewpoint_transfer.model_identity", return_value={}),
                      patch("scripts.viewpoint_transfer.file_sha", return_value="fixture"),
                      patch("scripts.viewpoint_transfer.AnomalyAnyCPU"),
                      patch("scripts.viewpoint_transfer.edit", side_effect=fake_edit) as edit_call):
                    generate(args)
                edit_call.assert_called_once()
                generated = json.loads((root / "manifest.json").read_text())
                self.assertEqual(generated["visible_views"], visible)
                self.assertEqual(generated["refinement_model_calls"], 0)
                for i, view in enumerate(VIEWS):
                    selected = read_rgb(root / view / "selected.png")
                    self.assertEqual(np.any(selected != images[i]), i < visible)
