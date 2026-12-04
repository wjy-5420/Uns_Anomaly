import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from fiveview.output import png, write_json
from fiveview.roi import file_sha
from fiveview.shared_patch import ViewState
from fiveview.types import VIEWS
from fiveview.visibility import Visibility
from scripts.viewpoint_transfer import generate, verified_inputs
from scripts.visibility_dataset import verify_package
from scripts.visibility_rois import reviewed_patch_vectors, run as publish_rois


class ReviewedVisibilityTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = self.root / "data"
        self.geometry = self.root / "geometry"
        source = self.data / "fixture/OK/S0001"
        source.mkdir(parents=True)
        self.mask = np.zeros((96, 96), bool)
        self.mask[44:53, 43:52] = True
        roi = np.ones_like(self.mask)
        vectors = np.zeros((*self.mask.shape, 5), np.uint8)
        rows, inputs, reviews = [], {}, {}
        for index, view in enumerate(VIEWS):
            value = np.full((*self.mask.shape, 3), 120 + index, np.uint8)
            original = source / f"fixture_0001_OK_{view}_20230101000000.jpg"
            Image.fromarray(value).save(original)
            inputs[view] = file_sha(original)
            visible = view in ("C1", "C3")
            state = ViewState.VISIBLE_REGISTERED if visible else ViewState.OCCLUDED_VERIFIED
            vectors[..., index][self.mask] = Visibility.VISIBLE if visible else Visibility.OCCLUDED_VERIFIED
            target = self.geometry / view
            active = self.mask if visible else np.zeros_like(self.mask)
            png(target / "projected-mask.png", active.astype(np.uint8) * 255)
            png(target / "roi.png", roi.astype(np.uint8) * 255)
            mapping = np.full((*self.mask.shape, 2), -1, np.int32)
            y, x = np.nonzero(active)
            mapping[active] = np.c_[x, y]
            np.savez_compressed(target / "canonical-map.npz", anchor_xy=mapping)
            rows.append({"view": view, "state": state,
                         "mask_sha256": file_sha(target / "projected-mask.png"),
                         "roi_sha256": file_sha(target / "roi.png"),
                         "mapping_sha256": file_sha(target / "canonical-map.npz")})
            reviews[view] = {"state": state, "roi_approved": True, "evidence": "Synthetic depth fixture"}
        self.vectors = self.geometry / "canonical-visibility.npz"
        np.savez_compressed(self.vectors, visibility=vectors)
        self.report = {"source_id": "fixture/OK/S0001/20230101000000", "defect_code": "HS",
                       "status": "review_required", "stages": {"P5": "numerical_candidate"},
                       "views": rows, "anchor_view": "C1", "image_sha256": inputs, "roi_method": "fixture"}
        self.review = self.root / "review.json"
        self.reviews = reviews
        self.bind_review()
        self.args = SimpleNamespace(data=self.data, geometry=self.geometry, review=self.review,
                                    models=self.root / "models", output=self.root / "package",
                                    seed=42, refine=False)

    def bind_review(self):
        self.report["canonical_visibility_sha256"] = file_sha(self.vectors)
        write_json(self.geometry / "manifest.json", self.report)
        self.geometry_sha = file_sha(self.geometry / "manifest.json")
        write_json(self.review, {"geometry_sha256": self.geometry_sha, "reviewer": "Fixture",
                                "views": self.reviews})

    def altered_pixel(self, value):
        with np.load(self.vectors) as saved:
            vectors = saved["visibility"]
        vectors[45, 45, 2] = value
        np.savez_compressed(self.vectors, visibility=vectors)
        self.bind_review()

    def test_whole_mask_unknown_blocks_before_editor(self):
        self.altered_pixel(Visibility.UNKNOWN)
        with patch("scripts.viewpoint_transfer.AnomalyAnyCPU") as editor:
            with self.assertRaisesRegex(ValueError, "whole canonical mask"):
                generate(self.args)
            editor.assert_not_called()

    def test_projection_cannot_omit_or_add_canonical_support(self):
        self.altered_pixel(Visibility.OCCLUDED_VERIFIED)
        with self.assertRaisesRegex(ValueError, "adds visible canonical support"):
            verified_inputs(self.args)

    def test_reviewed_vectors_feed_roi_and_dataset_cli_contract(self):
        def fake_edit(editor, source, mask, *_):
            edited = source.copy()
            edited[mask] -= 35
            return edited

        self.args.models.mkdir()
        weights = self.args.models / "weights"
        weights.mkdir()
        (weights / "ViT-L-14.pt").write_bytes(b"fixture")
        with (patch("scripts.viewpoint_transfer.model_identity", return_value={"fixture": True}),
              patch("scripts.viewpoint_transfer.AnomalyAnyCPU"),
              patch("scripts.viewpoint_transfer.edit", side_effect=fake_edit) as editor):
            generate(self.args)
        editor.assert_called_once()
        patches = reviewed_patch_vectors(self.data, self.geometry, self.review)
        self.assertEqual(patches["C3"][1].shape, (81, 5))
        self.assertFalse(patches["C2"][0].any())
        catalog = self.root / "catalog"
        case = catalog / "fixture"
        shutil.copytree(self.geometry, case)
        for name in ("camera_poses.png", "surface_pointcloud.ply", "correspondence_pairs.jpg", "visibility_review.jpg"):
            (case / name).write_bytes(b"fixture diagnostic reference")
        shutil.copyfile(self.review, self.root / "fixture.json")
        roi_output = self.root / "published"
        publish_rois(self.data, catalog, roi_output, ["fixture"], self.root)
        saved = json.loads((roi_output / "visibility_roi_manifest.json").read_text())
        self.assertEqual(saved["verified_shared_complete_five_view_instances"], 1)
        with Image.open(roi_output / "visibility_confidence/fixture-C3-pattern.png") as pattern:
            self.assertEqual(pattern.getpixel((45, 45)), 20)
        evidence = {self.geometry_sha: (self.geometry, self.review)}
        splits = {"fixture/S0001": "train"}
        result = verify_package(self.args.output, self.data, splits, evidence)
        self.assertTrue(result["eligible_for_training"])
        self.assertEqual(result["views"], dict(zip(VIEWS, ("NG", "OK", "NG", "OK", "OK"), strict=True)))
        with self.assertRaisesRegex(ValueError, "separately supplied"):
            verify_package(self.args.output, self.data, splits, {})
        spec_path = self.args.output / "manifest.json"
        spec = json.loads(spec_path.read_text())
        row = spec["views"][2]
        saved_mask = self.args.output / row["mask_path"]
        png(saved_mask, np.zeros_like(self.mask, dtype=np.uint8))
        row["mask_sha256"] = file_sha(saved_mask)
        write_json(spec_path, spec)
        with self.assertRaisesRegex(ValueError, "omitted reviewed"):
            verify_package(self.args.output, self.data, splits, evidence)
