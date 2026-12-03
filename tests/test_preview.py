"""Preview contract tests; fake editing is never treated as real inference."""
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from fiveview.preview import run_preview, select_products, severe_guide, token_index
from fiveview.data import inventory


class Tokenizer:
    def __init__(self):
        self.words = {}

    def __call__(self, text, add_special_tokens=True):
        ids = [self.words.setdefault(word, len(self.words) + 10) for word in text.split()]
        return {"input_ids": [1, *ids, 2] if add_special_tokens else ids}


class FakeEditor:
    def __init__(self, *args, **kwargs):
        self.pipeline = Namespace(tokenizer=Tokenizer())

    def edit(self, image, mask, **kwargs):
        return kwargs["guide_image"].copy()


class PreviewTests(unittest.TestCase):
    def test_severe_guides_preserve_outside_and_match_existing_types(self):
        image = np.full((512, 512, 3), 255, np.uint8)
        image[80:430, 90:420] = 60
        for code in ("HS", "ZW", "CH", "PS", "YW"):
            mask, guide, bounds = severe_guide(image, code, 42)
            np.testing.assert_array_equal(guide[~mask], image[~mask])
            self.assertGreater(np.max(np.abs(guide.astype(int) - image), axis=2).sum(), 10000)
            left, top, right, bottom = bounds
            self.assertEqual(mask[top:bottom, left:right].sum(), mask.sum())
            self.assertEqual(bounds, severe_guide(image, code, 42)[2])
        with self.assertRaisesRegex(ValueError, "appearance guides"):
            severe_guide(image, "QS", 42)
        with self.assertRaisesRegex(ValueError, "foreground"):
            severe_guide(np.full_like(image, 255), "HS", 42)

    def test_foreground_on_black_background_is_not_the_background(self):
        image = np.zeros((512, 512, 3), np.uint8)
        image[30:230, 20:220] = 140
        mask, _, _ = severe_guide(image, "ZW", 42)
        self.assertTrue(mask.any())
        self.assertFalse(mask[230:].any())
        self.assertFalse(mask[:, 220:].any())

    def test_two_distinct_products_ten_ordered_views_and_contact_sheets(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "raw"
            for item in ("alpha", "beta"):
                for status in ("OK", "NG"):
                    folder = raw / item / status
                    if status == "NG":
                        folder /= "HS"
                    folder /= "S0001"
                    folder.mkdir(parents=True)
                    for view in range(1, 6):
                        code = "_HS" if status == "NG" else ""
                        image = np.full((128, 128, 3), 255, np.uint8)
                        image[15:115, 15:115] = 40
                        Image.fromarray(image).save(folder / f"{item}_0001_{status}{code}_C{view}_20231101000000.jpg")
            products, observed, _ = inventory(raw)
            self.assertEqual(len(select_products(products, observed, 2)), 2)
            with self.assertRaisesRegex(ValueError, "distinct normal"):
                select_products(products, observed, 3)
            checkpoint = root / "fake-weights"
            checkpoint.write_bytes(b"not-real-weights")
            args = Namespace(data_root=raw, output=root / "previews", source=root,
                             weights=checkpoint, clip_weights=checkpoint, variant=None,
                             products=2, size=64, crop_size=64, steps=4,
                             edit_fraction=0.25, seed=42, threads=1, max_new_products=1)
            with patch("fiveview.preview.AnomalyAnyCPU", FakeEditor):
                report = run_preview(args)
            self.assertEqual(report["status"], "partial")
            self.assertEqual(report["generated_images"], 5)
            first_image = args.output / "alpha/C1/image.png"
            saved_bytes = first_image.read_bytes()
            args.resume = True
            with patch("fiveview.preview.AnomalyAnyCPU", FakeEditor):
                report = run_preview(args)
            self.assertEqual(saved_bytes, first_image.read_bytes())
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["generated_images"], 10)
            self.assertFalse(report["eligible_for_final_dataset"])
            self.assertFalse(report["multiview_consistency_verified"])
            for product in report["products"]:
                self.assertIn(product["code"], product["observed_source_codes"])
                self.assertEqual([v["view"] for v in product["views"]], ["C1", "C2", "C3", "C4", "C5"])
                with Image.open(args.output / f"{product['item']}-five-views.jpg") as sheet:
                    self.assertEqual(sheet.width, 1600)
            with Image.open(args.output / "overview.jpg") as overview:
                self.assertEqual(overview.height, 1136)
            with patch("fiveview.preview.AnomalyAnyCPU") as loader:
                self.assertEqual(run_preview(args)["generated_images"], 10)
                loader.assert_not_called()
            args.seed = 999
            with self.assertRaisesRegex(ValueError, "configuration/checkpoint"):
                run_preview(args)
            self.assertIn('"status": "complete"', (args.output / "run.json").read_text())
            args.resume = False
            with self.assertRaises(FileExistsError):
                run_preview(args)
            self.assertIn('"status": "complete"', (args.output / "run.json").read_text())

    def test_defect_token_selection(self):
        tokenizer = Tokenizer()
        self.assertEqual(token_index(tokenizer, "a product with large scratches", "scratches"), 5)
        with self.assertRaisesRegex(ValueError, "defect token"):
            token_index(tokenizer, "a product", "damage")


if __name__ == "__main__":
    unittest.main()
