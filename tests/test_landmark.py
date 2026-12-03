import unittest

import numpy as np

from fiveview.landmark import check_local, map_xy, rotation_affine
from fiveview.types import Camera, Correspondence


class LandmarkTests(unittest.TestCase):
    def test_quarter_turn_restores_rectangular_original_coordinates(self):
        raster = np.arange(35).reshape(5, 7)
        original = np.array([[0, 0], [6, 4], [1, 3]])
        for turns in range(4):
            rotated = np.rot90(raster, turns)
            affine = rotation_affine(raster.shape, turns)
            transformed = map_xy(affine, original).astype(int)
            np.testing.assert_array_equal(rotated[transformed[:, 1], transformed[:, 0]],
                                          raster[original[:, 1], original[:, 0]])
            np.testing.assert_allclose(map_xy(np.linalg.inv(affine), transformed), original)

    def test_known_visible_landmark_and_rejection_of_wrong_depth_or_feature(self):
        shape = (160, 160)
        roi = np.ones(shape, dtype=bool)
        focal = np.array([[100., 0, 80], [0, 100, 80], [0, 0, 1]])
        pose = np.eye(4)[:3]
        source = Camera(pose, focal, np.ones(shape), np.full(shape, 2.))
        target_pose = pose.copy()
        target_pose[0, 3] = .1
        target = Camera(target_pose, focal, np.ones(shape), np.full(shape, 2.))
        center = np.array([80., 80.])
        observed = center + [10, 0]
        a = np.array([(x,y) for x in range(48,115,12) for y in range(48,115,12)])
        pairs = Correspondence(a, a+[10, 0])
        mask, report, _ = check_local(source, target, pairs, center, observed, 12, roi, roi)
        self.assertEqual(report['status'], 'visible')
        self.assertTrue(mask[80,90])
        self.assertEqual(report['mask_method'], 'landmark_based_approximate_mask')
        occluder = Camera(target_pose, focal, np.full(shape,.7), target.confidence)
        for camera, annotation in ((occluder, observed), (target, observed+[15,0])):
            mask, report, _ = check_local(source, camera, pairs, center, annotation, 12, roi, roi)
            self.assertEqual(report['status'], 'excluded')
            self.assertFalse(mask.any())
