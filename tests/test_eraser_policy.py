import unittest
import numpy as np
from fiveview.scratch import narrow_scratch_guide, preserve_scratch_surface

class EraserPolicyTests(unittest.TestCase):
    def test_reproducible_and_outside_unchanged(self):
        source=np.full((128,128,3),140,np.uint8)
        baseline=np.zeros((128,128),bool)
        baseline[20:108,20:108]=True
        stats={'major_extent_px':60,'direction_deg':45,'mean_width_proxy_px':4,'signed_contrast':-20,'path_minor_offsets_px':[0]*12}
        mask,guide=narrow_scratch_guide(source,baseline,42,stats)
        m2,g2=narrow_scratch_guide(source,baseline,42,stats)
        np.testing.assert_array_equal(mask,m2)
        np.testing.assert_array_equal(guide,g2)
        self.assertFalse(np.any(mask & ~baseline))
        out,alpha=preserve_scratch_surface(source,guide,guide,mask,luminance_cap=24)
        np.testing.assert_array_equal(out[~mask],source[~mask])
        self.assertTrue(np.any(out!=source))
        self.assertTrue(np.all(alpha[~mask]==0))
        bad=guide.copy(); bad[0,0]=0
        with self.assertRaises(ValueError):
            preserve_scratch_surface(source,bad,guide,mask,luminance_cap=24)
