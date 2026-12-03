import unittest

import numpy as np

from fiveview.geometry import backproject, registration_metrics, reproject
from fiveview.registration import coordinate_audit, refine_pose
from fiveview.surface import projection_for_view, validate_surface_edit
from fiveview.types import Camera, Correspondence


def camera(depth=1.):
    return Camera(np.eye(4)[:3],np.array([[80.,0,64],[0,80,64],[0,0,1]]),
                  np.full((128,128),depth),np.full((128,128),2.))


class SurfaceGeometryTests(unittest.TestCase):
    def test_p90_original_coordinates_and_pose_roundtrip(self):
        c=camera()
        first=np.array([[20.,30.],[40.,50.],[60.,70.]])
        second=first+[[0,0],[3,4],[6,8]]
        metrics=registration_metrics(c,c,Correspondence(first,second))
        self.assertEqual(metrics['reprojectable_matches'],3)
        self.assertAlmostEqual(metrics['median_reprojection_error_px'],5.)
        self.assertAlmostEqual(metrics['p90_reprojection_error_px'],9.)
        self.assertLess(coordinate_audit(c,(128,128))['self_roundtrip_max_px'],1e-9)

    def test_failed_registration_never_becomes_occluded(self):
        mask=np.zeros((128,128),bool);mask[45:55,45:55]=True
        out,report=projection_for_view(mask,camera(),camera(.5),np.ones_like(mask),False,20)
        self.assertEqual(report['status'],'registration_failed')
        self.assertFalse(out.any())
        out,report=projection_for_view(mask,camera(),camera(.5),np.ones_like(mask),True,20)
        self.assertEqual(report['status'],'occluded')
        self.assertFalse(out.any())

    def test_projection_roi_loss_is_a_failure(self):
        mask=np.zeros((128,128),bool);mask[45:55,45:55]=True
        roi=np.zeros_like(mask);roi[10:30,10:30]=True
        out,report=projection_for_view(mask,camera(),camera(),roi,True,20)
        self.assertEqual(report['status'],'registration_failed')
        self.assertEqual(report['roi_loss_fraction'],1.)
        self.assertFalse(out.any())

    def test_even_one_level_of_change_outside_roi_is_rejected(self):
        image=np.full((32,32,3),100,np.uint8)
        mask=np.zeros((32,32),bool);mask[12:20,12:20]=True
        generated=image.copy();generated[mask]=130
        metrics=validate_surface_edit(image,generated,mask,mask)
        self.assertEqual(metrics['outside_roi_changed_pixels'],0)
        generated[0,0,0]+=1
        with self.assertRaisesRegex(ValueError,'escaped'):
            validate_surface_edit(image,generated,mask,mask)

    def test_pnp_is_validated_on_heldout_matches_not_only_fit_points(self):
        c=camera()
        rng=np.random.default_rng(20)
        xy=np.array([(x,y) for x in range(20,110,9) for y in range(20,110,9)],float)
        x,y=xy.astype(int).T
        c.depth[y,x]=rng.uniform(1.,2.,len(x))
        world=backproject(c,xy,c.depth[y,x])
        extrinsic=np.eye(4)[:3];extrinsic[0,3]=.35
        truth=Camera(extrinsic,c.intrinsic,c.depth,c.confidence)
        target,_=reproject(truth,world)
        refined,report=refine_pose(c,c,Correspondence(xy,target))
        self.assertTrue(report['accepted'],report)
        self.assertGreaterEqual(report['holdout_matches'],16)
        self.assertLess(report['holdout_after']['p90_reprojection_error_px'],1e-3)
        np.testing.assert_array_equal(refined.depth,c.depth)
        np.testing.assert_array_equal(refined.intrinsic,c.intrinsic)
        corrupted=target.copy();corrupted[::2]+=rng.uniform(-80,80,(len(target[::2]),2))
        _,report=refine_pose(c,c,Correspondence(xy,corrupted))
        self.assertFalse(report['accepted'])
