import json
from pathlib import Path
import tempfile
import unittest

from fiveview.types import VIEWS
from scripts.realiad_visibility_audit import write_csv
from scripts.recheck_visibility_observations import recheck


class ObservationRecheckTests(unittest.TestCase):
    def test_positive_unknown_and_missing_remain_distinct(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            folder = data / "eraser/NG/HS/S0001"
            folder.mkdir(parents=True)
            rows = []
            for view in VIEWS:
                original = folder / f"eraser_0001_NG_HS_{view}_20230101000000.jpg"
                if view != "C5":
                    original.touch()
                mask = original.with_suffix(".png")
                if view == "C1":
                    mask.touch()
                rows.append({"category": "eraser", "product_id": "eraser/S0001",
                             "capture_id": "eraser/NG/HS/S0001/20230101000000", "timestamp": "20230101000000",
                             "defect_type": "HS", "view_id": view,
                             "image_path": original.relative_to(data).as_posix() if view != "C5" else "",
                             "mask_path": mask.relative_to(data).as_posix() if view == "C1" else "",
                             "annotation_status": ("NG_ANNOTATED" if view == "C1"
                                                   else "MISSING_VIEW" if view == "C5" else "UNKNOWN_ANNOTATION"),
                             "mask_pixels": 8 if view == "C1" else "", "center_x": 2, "center_y": 3})
            manifest = root / "observations.csv"
            write_csv(manifest, rows)
            output = root / "out"
            recheck(data, manifest, output)
            report = json.loads((output / "recheck.json").read_text())
            self.assertEqual(report["states"], {"NG_ANNOTATED": 1, "UNKNOWN_ANNOTATION": 3, "MISSING_VIEW": 1})
            self.assertEqual(sum(report["complete_patterns"].values()), 0)
            self.assertIn("1????", (output / "category_defect_view_patterns.csv").read_text())
            rows.append(rows[0])
            write_csv(manifest, rows)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                recheck(data, manifest, output)
