"""Synthetic integration contracts only; fake editing is not real model inference."""
from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from fiveview.output import write_json
from fiveview.roi import file_sha
from fiveview.surface import run_surface
from fiveview.types import Capture, Product


class Tokenizer:
    def __init__(self): self.words={}
    def __call__(self,text,add_special_tokens=True):
        ids=[self.words.setdefault(w,len(self.words)+10) for w in text.split()]
        return {'input_ids':[0,*ids,1] if add_special_tokens else ids}


class FakeEditor:
    loads=0
    seeds=[]
    def __init__(self,*args,**kwargs):
        type(self).loads+=1
        self.pipeline=Namespace(tokenizer=Tokenizer())
    def edit(self,image,mask,**kwargs):
        type(self).seeds.append(kwargs['seed'])
        result=image.copy();result[mask]=150
        return result


class SurfacePipelineTests(unittest.TestCase):
    def fixture(self,root,*,failed=False,hashes=True):
        image=np.full((128,128,3),60,np.uint8)
        raw=root/'raw';raw.mkdir()
        captures=[]
        for view in ['C1','C2','C3','C4','C5']:
            path=raw/(view+'.png');Image.fromarray(image).save(path)
            captures.append(Capture(view,path,None))
        product=Product('mint','0001','OK','20231101000000',tuple(captures))
        reg=root/'registration';reg.mkdir()
        records,geometries,pairs=[],[],[]
        xy=np.array([(x,y) for x in range(16,115,9) for y in range(16,115,9)],float)
        for i,capture in enumerate(captures):
            extrinsic=np.eye(4)[:3]
            if failed and i: extrinsic[0,3]=100.
            camera_file=capture.view+'-geometry.npz'
            np.savez_compressed(reg/camera_file,extrinsic=extrinsic,
                intrinsic=np.array([[80.,0,64],[0,80,64],[0,0,1]]),depth=np.ones((128,128)),
                confidence=np.full((128,128),2.))
            geometries.append({'view':capture.view,'file':camera_file})
            record={'view':capture.view,'image':str(capture.image),'height':128,'width':128}
            if hashes: record['image_sha256']=file_sha(capture.image)
            records.append(record)
            if i:
                pair_file='C1-'+capture.view+'-matches.npz'
                np.savez_compressed(reg/pair_file,first_xy=xy,second_xy=xy)
                pairs.append({'first_view':'C1','second_view':capture.view,'file':pair_file,'preprocessing':[]})
        write_json(reg/'probe.json',{'source_id':product.source_id,'views':[c.view for c in captures],
            'anchor_view':'C1','inputs':records,'artifacts':{'geometry':geometries,'pairs':pairs}})
        config=root/'rois.toml';config.write_text('synthetic registry replaced by test double')
        y,x=np.indices((128,128))
        excluded=(x-64)**2+(y-64)**2<16**2
        roi=(x>8)&(x<120)&(y>8)&(y<120)&~excluded
        class Registry:
            def __init__(self,*args): pass
            def apply(self,*args):
                return [roi.copy() for _ in captures],[excluded.copy() for _ in captures],[
                    {'view':c.view,'status':'valid','method':'synthetic_fixture','version':'fixture'} for c in captures]
        args=Namespace(data_root=raw,source_id=product.source_id,roi_config=config,registration=reg,
            output=root/'generated',defect_id='fixture-one-defect',defect_code='YW',radius=6,
            refine_pose=False,generate=True,source=root,weights=root,clip_weights=root,
            normal_prompt='a photo of a mint',prompt='a photo of a mint with debris',defect_word='debris',
            seed=123,size=64,steps=4,edit_fraction=.5,threads=1,variant=None)
        args.projection_review=None
        return args,product,[image.copy() for _ in captures],Registry

    def execute(self,root,*,review=True,**kwargs):
        args,product,images,registry=self.fixture(root,**kwargs)
        FakeEditor.loads=0;FakeEditor.seeds=[]
        with patch('fiveview.surface.product_input',return_value=(product,images)), \
             patch('fiveview.surface.ROIRegistry',registry),patch('fiveview.surface.AnomalyAnyCPU',FakeEditor):
            if review and not kwargs.get('failed') and kwargs.get('hashes',True):
                args.generate=False;args.output=root/'projection'
                projected=run_surface(args)
                self.assertEqual(projected['status'],'projected_pending_surface_review')
                data={k:projected[k] for k in ('source_id','defect_id','anchor_view','registration_sha256','roi_config_sha256')}
                data.update(reviewer='analytic_test_fixture',rationale='Known identical synthetic plane cameras',
                    views={v['view']:{'status':v['status'],'surface_or_visibility_verified':True,
                                     'mask_sha256':file_sha(args.output/v['view']/'projected-mask.png')}
                           for v in projected['views']})
                args.projection_review=root/'review.json';write_json(args.projection_review,data)
                args.generate=True;args.output=root/'generated'
            report=run_surface(args)
        return args,report

    def test_one_anchor_mask_one_model_load_and_five_ordered_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            args,report=self.execute(Path(temp))
            self.assertEqual(report['status'],'generated_validated')
            self.assertEqual(report['defect_id'],'fixture-one-defect')
            self.assertEqual(report['generated_views'],5)
            self.assertTrue(report['five_visible_generated'])
            self.assertFalse(report['independent_target_masks_used'])
            self.assertEqual(FakeEditor.loads,1)
            self.assertEqual(FakeEditor.seeds,[123]*5)
            self.assertEqual([v['view'] for v in report['views']],['C1','C2','C3','C4','C5'])
            anchor=np.asarray(Image.open(args.output/'anchor-mask.png'))
            for view in report['views']:
                self.assertEqual(view['outside_roi_changed_pixels'],0)
                self.assertEqual(view['outside_mask_changed_pixels'],0)
                np.testing.assert_array_equal(np.asarray(Image.open(args.output/view['view']/'projected-mask.png')),anchor)
                self.assertTrue((args.output/view['view']/'generated.png').is_file())

    def test_bad_registration_blocks_all_generation_without_fallback_masks(self):
        with tempfile.TemporaryDirectory() as temp:
            args,report=self.execute(Path(temp),failed=True)
            self.assertEqual(report['status'],'blocked')
            self.assertEqual(FakeEditor.loads,0)
            self.assertEqual(report['generated_views'],0)
            for view in report['views'][1:]:
                self.assertEqual(view['status'],'registration_failed')
                self.assertIsNone(view['changed_pixels'])
                self.assertFalse(np.asarray(Image.open(args.output/view['view']/'projected-mask.png')).any())

    def test_legacy_missing_input_hashes_are_diagnostic_only(self):
        with tempfile.TemporaryDirectory() as temp:
            _,report=self.execute(Path(temp),hashes=False)
            self.assertEqual(report['status'],'blocked')
            self.assertEqual(FakeEditor.loads,0)

    def test_numerical_fit_without_physical_surface_review_cannot_generate(self):
        with tempfile.TemporaryDirectory() as temp:
            _,report=self.execute(Path(temp),review=False)
            self.assertEqual(report['status'],'blocked')
            self.assertIn('Physical surface',report['blocked_reason'])
            self.assertEqual(FakeEditor.loads,0)

    def test_registration_for_another_product_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            args,product,images,registry=self.fixture(root)
            data=json.loads((args.registration/'probe.json').read_text());data['source_id']='wrong/product'
            write_json(args.registration/'probe.json',data)
            with patch('fiveview.surface.product_input',return_value=(product,images)), \
                 patch('fiveview.surface.ROIRegistry',registry),patch('fiveview.surface.AnomalyAnyCPU') as model:
                with self.assertRaisesRegex(ValueError,'product ID'):
                    run_surface(args)
                model.assert_not_called()
