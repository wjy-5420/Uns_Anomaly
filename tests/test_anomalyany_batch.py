import unittest

import numpy as np
from PIL import Image
import torch

from fiveview.anomalyany_batch import SampleAttention
from fiveview.anomalyany_cpu import composite_edit


class BatchAttentionTests(unittest.TestCase):
    def test_cfg_indexing_keeps_only_the_selected_samples_heads(self):
        class Store:
            def get_average_attention(self):
                # Two heads per sample with all unconditional rows first.
                return {'mid_cross': [torch.arange(12).reshape(12, 1, 1)]}

        store = Store()
        self.assertEqual(
            SampleAttention(store, 1, 3).get_average_attention()['mid_cross'][0].flatten().tolist(),
            [2, 3, 8, 9],
        )

    def test_composite_preserves_original_pixels_outside_each_mask(self):
        image = np.full((4, 6, 3), 100, np.uint8)
        generated = Image.new('RGB', (2, 2), (200, 30, 10))
        for column in (1, 4):
            mask = np.zeros(image.shape[:2], bool)
            mask[:, column] = True
            result = composite_edit(image, mask, generated)
            np.testing.assert_array_equal(result[~mask], image[~mask])
            np.testing.assert_array_equal(result[mask], np.tile([200, 30, 10], (4, 1)))
