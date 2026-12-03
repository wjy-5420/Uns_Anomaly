import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from fiveview.roi import align_roi, read_mask, silhouette_candidate


class ROITests(unittest.TestCase):
    def test_alignment_preserves_a_hole_and_reports_holdout(self):
        rng = np.random.default_rng(1)
        reference = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        y, x = np.indices((256, 256))
        excluded = (x-128)**2+(y-128)**2 < 22**2
        roi = ((x-128)**2+(y-128)**2 < 110**2) & ~excluded
        target = cv2.warpAffine(reference, np.float32([[1,0,8],[0,1,-4]]), (256,256))
        aligned, holes, report = align_roi(reference,target,roi,excluded)
        self.assertEqual(report['status'],'valid',report)
        self.assertGreaterEqual(report['heldout_matches'],12)
        self.assertLess(report['p90_px'],1.)
        self.assertTrue(holes[124,136])
        self.assertFalse(aligned[124,136])
        self.assertFalse((aligned&holes).any())

    def test_textureless_alignment_is_review_not_an_identity_fallback(self):
        image = np.zeros((128,128,3),np.uint8)
        mask = np.ones((128,128),bool)
        aligned, holes, report = align_roi(image,image,mask,~mask)
        self.assertIsNone(aligned)
        self.assertIsNone(holes)
        self.assertEqual(report['status'],'review_required')

    def test_binary_original_size_roi_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'roi.png'
            Image.fromarray(np.full((20,30),127,np.uint8)).save(path)
            with self.assertRaisesRegex(ValueError,'binary'):
                read_mask(path,(20,30))
            Image.fromarray(np.full((20,30),255,np.uint8)).save(path)
            self.assertTrue(read_mask(path,(20,30)).all())
            with self.assertRaises(ValueError):
                read_mask(path,(30,20))

    def test_low_texture_silhouette_never_auto_approves_surface_roi(self):
        first=np.zeros((256,256,3),np.uint8);first[35:220,40:220]=180
        first[100:145,100:145]=0
        roi=np.zeros((256,256),bool);roi[50:205,55:205]=True;roi[85:160,85:160]=False
        excluded=~roi
        second=cv2.warpAffine(first,np.float32([[1,0,5],[0,1,2]]),(256,256))
        mask,forbidden,report=silhouette_candidate(first,second,roi,excluded)
        self.assertIsNotNone(mask)
        self.assertFalse(mask[124,127])
        self.assertFalse((mask&forbidden).any())
        self.assertEqual(report['status'],'review_required')
        self.assertTrue(report['not_physical_surface_registration'])

    def test_exact_product_lookup_orders_views_and_rejects_duplicates(self):
        from fiveview.roi import product_input
        for doubled in (False, True):
            with self.subTest(doubled=doubled), tempfile.TemporaryDirectory() as temp:
                root=Path(temp)
                base=root/'mint'
                if doubled: base=base/'mint'
                base=base/'OK'/'S2'; base.mkdir(parents=True)
                for i in (5,3,1,4,2):
                    Image.fromarray(np.full((24,32,3),i,np.uint8)).save(
                        base/f'mint_0002_OK_C{i}_20230908131600.jpg')
                product, images=product_input(root,'mint/OK/S0002/20230908131600')
                self.assertEqual([c.view for c in product.captures],['C1','C2','C3','C4','C5'])
                self.assertEqual([int(a[0,0,0]) for a in images],[1,2,3,4,5])
                duplicate=base/'mint__0002_OK_C1_20230908131600.jpg'
                duplicate.write_bytes(product.captures[0].image.read_bytes())
                with self.assertRaisesRegex(ValueError,'Duplicate'):
                    product_input(root,product.source_id)
