import unittest
import numpy as np

from fiveview.scratch import (
    narrow_scratch_guide,
    adaptive_scratch_surface,
    scratch_zones,
)


class EraserAdaptiveTests(unittest.TestCase):

    def test_core_and_background_preservation(self):
        source = np.full((128, 128, 3), 140, np.uint8)
        baseline = np.zeros((128, 128), bool)
        baseline[20:108, 20:108] = True

        stats = {
            "major_extent_px": 60,
            "direction_deg": 45,
            "mean_width_proxy_px": 4,
            "signed_contrast": -20,
            "path_minor_offsets_px": [0] * 12,
        }

        mask, guide = narrow_scratch_guide(
            source, baseline, 42, stats
        )

        edited = guide.copy()

        result, _ = adaptive_scratch_surface(
            source, edited, guide, mask,
            luminance_cap=24
        )

        core, _, _, distance = scratch_zones(
            source, guide, mask
        )

        self.assertTrue(core.any())
        self.assertTrue(np.any(result != source))

        np.testing.assert_array_equal(
            result[core], edited[core]
        )

        np.testing.assert_array_equal(
            result[~mask], source[~mask]
        )

        np.testing.assert_array_equal(
            result[distance >= 7],
            source[distance >= 7]
        )

        repeated, _ = adaptive_scratch_surface(
            source, edited, guide, mask,
            luminance_cap=24
        )

        np.testing.assert_array_equal(result, repeated)


if __name__ == "__main__":
    unittest.main()
