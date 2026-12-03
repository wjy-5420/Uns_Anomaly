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

    def test_checkpoint_is_preserved_when_memory_fails_and_lock_is_released(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from fiveview.experiment import experiment_lock, resumable_run
        from fiveview.output import write_json

        with TemporaryDirectory() as folder:
            root=Path(folder)
            args=SimpleNamespace(output=root/'output',data=root/'raw')

            @resumable_run
            def once(config):
                write_json(config.output/'manifest.json', {'completed':['C2']})
                raise MemoryError('test allocation failure')

            with self.assertRaises(MemoryError):
                once(args)
            with experiment_lock(args.output):
                with self.assertRaisesRegex(RuntimeError,'already running'):
                    once(args)
            self.assertEqual(json.loads((args.output/'manifest.json').read_text())['completed'],['C2'])
            failure=json.loads(next(args.output.glob('failure-*.json')).read_text())
            self.assertEqual(failure['state'],'RESOURCE_BLOCKED')
            self.assertTrue(failure['resumable'])

    def test_independent_hole_protects_bright_inner_wall(self):
        from fiveview.mint_roi import reviewed_edit_masks, stress_mask
        image=np.zeros((240,240,3),np.uint8)
        cv2.circle(image,(120,120),96,(200,200,200),-1)
        cv2.ellipse(image,(120,125),(33,27),0,0,360,(170,170,170),-1)
        cv2.ellipse(image,(120,130),(30,14),0,0,360,(0,0,0),-1)
        label={'shapes':[
            {'label':'outer','shape_type':'circle','points':[[120,120],[216,120]]},
            {'label':'hole','shape_type':'polygon','points':[[82,100],[158,100],[158,154],[82,154]]}]}
        masks=reviewed_edit_masks(image,label)
        self.assertFalse(masks['allowed'][105,120])
        final=clip_defect(stress_mask(masks),masks['allowed'])
        self.assertGreater(final.sum(),64)
        self.assertFalse((final&masks['hole']).any())

    def test_lighting_adaptation_preserves_target_outside_and_strong_cutoff_sweep(self):
        from fiveview.shared_patch import defect_layers, lighting_adjusted_residual, threshold_audit
        light=np.full((96,96,3),100,np.uint8)
        dark=np.full_like(light,70)
        support=np.zeros((96,96),bool)
        support[36:60,36:60]=True
        edited=light.copy()
        edited[44:52,45:52]=160
        transform=np.array([[1.,0,4],[0,1.,0]])
        shifted=np.roll(support,4,axis=1)
        layer=defect_layers(light,edited,support)
        out,meta=lighting_adjusted_residual(light,layer,dark,shifted,transform)
        self.assertTrue(np.array_equal(out[~shifted],dark[~shifted]))
        self.assertLess(meta['brightness_scale'],1)
        audit=threshold_audit(light,edited,dark,out,support,shifted,transform)
        self.assertEqual(audit['rgb_delta_iou']['1'],1)
        self.assertEqual(set(audit['highpass_iou']),{'6','12','18','24'})
