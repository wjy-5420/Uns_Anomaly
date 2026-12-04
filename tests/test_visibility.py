import unittest

import numpy as np

from fiveview.shared_patch import ViewState
from fiveview.types import VIEWS
from fiveview.visibility import (
    Visibility, dataset_eligible, eligible_generation_patterns, product_label, raster_label, template_consensus,
    verify_split, visibility_rois,
)


class VisibilityContracts(unittest.TestCase):
    def test_partition_is_based_on_full_visibility_vector(self):
        roi = np.ones((1, 4), bool)
        state = Visibility
        vectors = np.array([[
            [1, 0, 2, 2, 2],
            [1, 2, 2, 2, 3],
            [1, 2, 2, 1, 3],
            [1, 1, 1, 1, 1],
        ]])
        res = visibility_rois(roi, vectors, 0)
        self.assertEqual(res["pattern"].tolist(), [[0, 16, 18, 31]])
        self.assertTrue(res["unknown"][0, 0])
        self.assertTrue(res["exclusive"][0, 1])
        self.assertTrue(res["shared"][0, 2])
        self.assertTrue(res["global"][0, 3])
        self.assertEqual(int(state.UNKNOWN), 0)

    def test_template_keeps_only_agreement_and_support(self):
        patterns = np.array([[[1, 2, 3, 4]], [[1, 8, 0, 4]], [[0, 2, 0, 0]]])
        stable, support = template_consensus(patterns)
        self.assertEqual(stable.tolist(), [[1, 0, 0, 4]])
        self.assertEqual(support.tolist(), [[2, 3, 1, 2]])

    def test_statistics_do_not_force_geometry(self):
        frequency = {1: 10, 3: 4, 31: 100}
        self.assertEqual(eligible_generation_patterns(frequency, [0, 1, 3], development_approved=True), [1, 3])
        self.assertEqual(eligible_generation_patterns(frequency, [1, 3], development_approved=False), [])

    def test_or_is_independent_from_dataset_approval(self):
        labels = dict.fromkeys(VIEWS, "OK")
        self.assertEqual(product_label(labels), "OK")
        for n in range(1, 6):
            partial = {view: "NG" if i < n else "OK" for i, view in enumerate(VIEWS)}
            self.assertEqual(product_label(partial), "NG")
            self.assertTrue(dataset_eligible(partial, True, True))
        labels["C2"] = "UNKNOWN"
        self.assertEqual(product_label(labels), "UNKNOWN")
        labels["C4"] = "NG"
        self.assertEqual(product_label(labels), "NG")
        self.assertFalse(dataset_eligible(labels, True, True))

    def test_unchanged_invisible_and_leakage(self):
        initial = np.zeros((3, 4, 3), np.uint8)
        changed = initial.copy()
        changed[1, 1] = 1
        mask = np.zeros((3, 4), bool)
        self.assertEqual(raster_label(initial, initial, mask, ViewState.OCCLUDED_VERIFIED, verified=True), "OK")
        self.assertEqual(raster_label(initial, changed, mask, ViewState.OCCLUDED_VERIFIED, verified=True), "UNKNOWN")
        mask[1, 1] = True
        self.assertEqual(raster_label(initial, changed, mask, ViewState.VISIBLE_REGISTERED, verified=True), "NG")
        self.assertEqual(raster_label(initial, changed, mask, ViewState.VISIBLE_REGISTERED, verified=False), "UNKNOWN")
        with self.assertRaisesRegex(ValueError, "split boundary"):
            verify_split([("eraser/S0001", "train"), ("eraser/S0001", "test")])
