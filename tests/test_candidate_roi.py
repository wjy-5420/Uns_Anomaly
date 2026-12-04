import copy
import unittest

import numpy as np

from fiveview.candidate_roi import assess_transfer, bbox_matrix, detached_split
from fiveview.types import Correspondence, VIEWS
from scripts.candidate_landmark_review import validate_review
from scripts.visibility_candidate_research import peaks, state_vector


class CandidateROITests(unittest.TestCase):
    def test_transfer_requires_heldout_features_around_the_patch_and_roi_integrity(self):
        source = np.zeros((128, 128), bool)
        target = source.copy()
        source[10:110, 10:110] = True
        target[12:112, 13:113] = True
        mask = np.zeros_like(source)
        mask[57:64, 56:65] = True
        xy = np.array([(x, y) for x in (40, 60, 80) for y in (40, 60, 80)], float)
        points = Correspondence(xy, xy+[3, 2])
        matrix = bbox_matrix(source, target)
        moved, review = assess_transfer(matrix, mask, target, points, np.array([60., 60.]))
        self.assertTrue(review["screen_pass"])
        self.assertEqual(review["intrusion_px"], 0)
        np.testing.assert_array_equal(moved, np.roll(mask, (2, 3), (0, 1)))
        target[60, 60] = False
        _, rejected = assess_transfer(matrix, mask, target, points, np.array([60., 60.]))
        self.assertEqual(rejected["reason"], "product_roi_or_area_check_failed")
        side = xy + [0, 32]
        _, rejected = assess_transfer(matrix, mask, source, Correspondence(side, side+[3, 2]), np.array([60., 60.]))
        self.assertEqual(rejected["reason"], "independent_local_correspondence_gate_failed")

    def test_detached_tiles_and_duplicate_hotspot_suppression(self):
        points = np.array([[3, 3], [4, 4], [35, 4], [36, 4], [101, 3]], float)
        fit, heldout = detached_split(Correspondence(points, points))
        self.assertFalse(set(map(tuple, fit.first_xy//32)) & set(map(tuple, heldout.first_xy//32)))
        rows = [{"center_x": x, "center_y": y, "width": 1000, "height": 1000,
                 "capture_id": str(i), "mask_pixels": 90}
                for i, (x, y) in enumerate([(100, 100)]*7+[(700, 700)]*4)]
        self.assertEqual([r[0] for r in peaks(rows)], [7, 4])

    def test_failed_local_registration_does_not_certify_nonvisibility(self):
        states = state_vector({"views": [{"view": "C4", "state": "VISIBLE_REGISTRATION_FAILED",
                                         "registration_pass": True, "local_match_pass": False}]})
        self.assertEqual(states["C4"]["visibility"], "UNKNOWN")
        self.assertEqual(states["C4"]["registration"], "REGISTRATION_FAILED")
        self.assertEqual(states["C5"]["visibility"], "UNKNOWN")

    def test_manual_landmarks_are_bound_to_inputs_and_kept_separate(self):
        p = {"candidate_id": "fixture", "source_id": "fixture/OK/S1/t",
             "reference_view": "C2", "candidate_geometry_sha256": "geometry",
             "image_sha256": dict.fromkeys(VIEWS, "source"), "image_sizes": dict.fromkeys(VIEWS, [100, 100])}
        r = {**p, "reviewer": "Fixture", "views": {v: dict(visibility="UNKNOWN", note="",
                                                          independent_evidence="") for v in VIEWS},
             "landmarks": {"fit-point": {"role": "fit", "points": {"C2": [20, 33], "C4": [30, 43]}},
                           "test-point": {"role": "evaluation", "points": {"C2": [40, 33], "C4": [50, 43]}}}}
        result = validate_review(p, r)
        self.assertFalse(result["generation_approved"])
        self.assertEqual(result["landmark_counts"], {"fit": 1, "evaluation": 1})
        overlap = copy.deepcopy(r)
        overlap["landmarks"]["test-point"]["points"]["C2"] = [21, 33]
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_review(p, overlap)
        r["views"]["C1"].update(visibility="OCCLUDED_VERIFIED", note="Colour pattern differs")
        with self.assertRaisesRegex(ValueError, "Independent non-visibility"):
            validate_review(p, r)
