import unittest

import cv2
import numpy as np

from fiveview.mint_roi import clip_defect, mint_masks
from fiveview.shared_patch import ViewState, product_eligible, shared_residual


class QualityTests(unittest.TestCase):
    def test_mint_topology_protects_offset_hole_and_rejects_empty_edit(self):
        for location in ((103,107),(147,128)):
            image = np.zeros((240,280,3),np.uint8)
            cv2.ellipse(image,location,(75,63),20,0,360,(197,197,197),-1)
            cv2.ellipse(image,location,(30,23),25,0,360,(0,0,0),-1)
            x,y=location
            for method in ('contour','topology'):
                m=mint_masks(image,method)
                self.assertTrue(m['outer'][y,x] and m['hole'][y,x])
                self.assertFalse(m['allowed'][y,x])
                final=clip_defect(m['outer'],m['allowed'])
                self.assertFalse((final & (m['hole']|m['background'])).any())
                with self.assertRaisesRegex(ValueError,'editable'):
                    clip_defect(m['hole'],m['allowed'])

    def test_transfer_residual_preserves_target_lighting_and_roi(self):
        source=np.full((64,64,3),100,np.uint8)
        source_mask=np.zeros((64,64),bool);source_mask[24:34,24:34]=True
        changed=source.copy();changed[source_mask]=145
        target=np.full_like(source,140)
        target_mask=np.roll(source_mask,8,axis=1)
        matrix=np.array([[1,0,8],[0,1,0]],float)
        result=shared_residual(source,changed,source_mask,target,target_mask,matrix)
        self.assertTrue((result[target_mask]==185).all())
        self.assertTrue((result[~target_mask]==140).all())

    def test_unknown_and_partial_views_do_not_qualify(self):
        states={f'C{i}':ViewState.GENERATED_VERIFIED for i in range(1,6)}
        states['C3']=ViewState.VISIBILITY_UNKNOWN
        self.assertFalse(product_eligible(states,True,True))
        states['C3']=ViewState.OCCLUDED_VERIFIED
        self.assertFalse(product_eligible(states,False,True))
        self.assertTrue(product_eligible(states,True,True))
