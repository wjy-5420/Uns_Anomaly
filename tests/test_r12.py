"""Regression tests for the real AnomalyAny preparation contract."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from PIL import Image

from fiveview.r12 import (fill_category, job_pair, local_offset, parse, plan, read_jobs, save_mask,
                          reusable_validation, stable_key, validate_batch, write_jobs, write_json)
from fiveview.r12_validation import (CONFIG, EXPLORATORY, ORIGINAL, READY, SCHEMA,
                                     VISIBILITY, SplitIndex, Validator, capture_key)
from fiveview.roi import file_sha


def put(root, rel, image):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)
    return path


class R12Tests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cv2.setNumThreads(2)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / 'dataset'
        self.data.mkdir()
        self.normal = {}
        scenes = np.zeros((1024, 1024, 3), np.uint8)
        scenes[200:800, 200:800] = 200
        for n in range(1, 4):
            scenes[300:320, 300:320] = 100 + 30 * n
            paths = {}
            for v in range(1, 6):
                view = f'C{v}'
                paths[view] = f'eraser/OK/S{n:04}/eraser_{n:04}_OK_{view}_20231021130235.jpg'
                put(self.data, paths[view], scenes)
            self.normal[capture_key(paths['C1'])[0]] = paths
        self.capture = next(iter(self.normal))
        self.source = 'eraser/NG/HS/S0007/eraser_0007_NG_HS_C2_20231023093100.png'
        self.mask = np.zeros((1024, 1024), dtype=np.bool_)
        self.mask[496:521, 496:521] = True
        put(self.data, str(Path(self.source).with_suffix('.jpg')), scenes)
        save_mask(self.data / self.source, self.mask)
        self.guide = self.root / 'guide.png'
        save_mask(self.guide, self.mask)

    def validator(self, split=None):
        return Validator(self.data, self.normal, split)

    def job(self, **overrides):
        images = self.normal[self.capture]
        return {
            'schema_version': SCHEMA, 'job_id': '1' * 24, 'category': 'eraser',
            'defect_type': 'HS', 'target_view': 'C2', 'normal_capture_id': self.capture,
            'normal_images': images, 'normal_image_hashes': {v: file_sha(self.data / p) for v, p in images.items()},
            'source_ng_mask': self.source, 'source_ng_mask_sha256': file_sha(self.data / self.source),
            'guidance_mask': str(self.guide), 'guidance_mask_sha256': file_sha(self.guide),
            'mask_area': int(self.mask.sum()), 'crop': [384, 384, 640, 640],
            'augmentation': ORIGINAL, 'evidence_level': 'A', 'visibility_status': VISIBILITY,
            'generation_config': CONFIG, 'seed': 42, **overrides,
        }

    def args(self, **overrides):
        from argparse import Namespace
        return Namespace(**{'seed': 42, 'target_per_class': 2, 'max_source_reuse': 3,
                            'max_normal_reuse': 1, 'max_target_reuse': 1, 'max_attempts': 3,
                            'max_augmentations': 0, 'max_placement_offset': 0, 'max_view_fraction': 1.0,
                            'max_type_fraction': 1.0, **overrides})

    def source_row(self):
        return {'source': self.source, 'sha256': file_sha(self.data / self.source), 'area': int(self.mask.sum()),
                'view': 'C2', 'category': 'eraser', 'defect_type': 'HS'}

    def test_schema_round_trip_and_source_capture_identity(self):
        checked = self.validator().validate(self.job())
        self.assertEqual(checked['validation_status'], READY)
        self.assertEqual(checked['split_status'], EXPLORATORY)
        self.assertIsNone(checked['normal_physical_product_id'])
        self.assertEqual(checked['source_ng_capture_id'], 'eraser/NG/HS/S0007/20231023093100')
        checkpoint = self.root / 'job_manifest.jsonl'
        write_jobs(checkpoint, [checked])
        self.assertEqual(self.validator().validate(read_jobs(checkpoint)[0]), checked)

    def test_empty_mask_rejected(self):
        save_mask(self.guide, np.zeros_like(self.mask))
        with self.assertRaisesRegex(ValueError, 'EMPTY_MASK'):
            self.validator().validate(self.job())

    def test_real_latent_disappearance_rejected(self):
        self.mask[:] = False
        self.mask[500, 500] = True
        save_mask(self.guide, self.mask)
        save_mask(self.data / self.source, self.mask)
        with self.assertRaisesRegex(ValueError, 'selected latent resolution'):
            self.validator().validate(self.job())

    def test_bad_and_clipped_crop_rejected(self):
        for crop, reason in (([-1, 0, 255, 256], 'INVALID_CROP'),
                             ([510, 384, 766, 640], 'MASK_CLIPPED_CROP')):
            with self.subTest(crop=crop), self.assertRaisesRegex(ValueError, reason):
                self.validator().validate(self.job(crop=crop))

    def test_local_offset_requires_entire_shape_and_bounded_distance(self):
        mask = np.zeros((24, 24), dtype=np.bool_)
        mask[10:13, 10:13] = True
        foreground = np.zeros_like(mask)
        foreground[10:13, 14:17] = True
        packed = np.packbits(foreground, bitorder='little')
        self.assertIsNone(local_offset(mask, packed, 3))
        self.assertEqual(local_offset(mask, packed, 4), [4, 0])
        foreground[10, 14] = False
        self.assertIsNone(local_offset(mask, np.packbits(foreground, bitorder='little'), 4))

    def test_bad_hash_and_wrong_capture_rejected(self):
        for changes, reason in (({'guidance_mask_sha256': '0'*64}, 'GUIDANCE_HASH_MISMATCH'),
                                ({'source_ng_mask_sha256': '0'*64}, 'SOURCE_HASH_MISMATCH'),
                                ({'normal_capture_id': 'eraser/OK/OK/S9999/20231021130235'},
                                 'NORMAL_CAPTURE_MISMATCH')):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, reason):
                self.validator().validate(self.job(**changes))

    def test_pair_duplicate_rejected_even_if_seed_and_id_differ(self):
        first = self.job()
        second = self.job(job_id='2' * 24, seed=71)
        valid, bad = validate_batch([(j['job_id'], j) for j in [first, first, second]],
                                    self.validator().validate)
        self.assertEqual(len(valid), 1)
        self.assertEqual([x['reason'] for x in bad], ['DUPLICATE_JOB_ID', 'DUPLICATE_TARGET_AND_MASK'])

    def test_split_requires_both_origins_and_blocks_serial_leak(self):
        assignments = {p: 'train' for p in self.normal[self.capture].values()}
        source_image = str(Path(self.source).with_suffix('.jpg'))
        split_path = self.root / 'split.json'

        def check(expected):
            split_path.write_text(json.dumps({'authority': 'OFFICIAL_REAL_IAD',
                                              'provenance': 'unit test only', 'images': assignments}))
            self.assertEqual(self.validator(SplitIndex(split_path)).validate(self.job())['split_status'],
                             expected)

        check('NON_TRAIN_OR_UNKNOWN')
        assignments[source_image] = 'train'
        check('TRAIN_SOURCES_CONFIRMED')
        assignments[source_image.replace('20231023093100', '20231023093101')] = 'test'
        check('SPLIT_LEAK_BLOCKED')

    def run_fill(self, args, accepted, accept=None):
        return fill_category('eraser', accepted, self.normal, [self.source_row()],
                             lambda _: 'B', self.validator(), args,
                             accept or (lambda job, _: accepted.append(job)))

    def test_seed_and_resume_preserve_ids_and_target(self):
        one_go, interrupted, repeated = [], [], []
        args = self.args()
        self.run_fill(args, one_go)
        self.run_fill(args, repeated)

        def accept_then_stop(job, mask):
            interrupted.append(job)
            raise InterruptedError

        with self.assertRaises(InterruptedError):
            self.run_fill(args, interrupted, accept_then_stop)
        first = interrupted[0]
        self.run_fill(args, interrupted)
        self.run_fill(args, interrupted)
        self.assertEqual(len(one_go), 2)
        self.assertEqual([j['job_id'] for j in one_go], [j['job_id'] for j in repeated])
        self.assertEqual([j['job_id'] for j in one_go], [j['job_id'] for j in interrupted])
        self.assertEqual(interrupted[0], first)
        self.assertEqual(len({job_pair(j) for j in interrupted}), 2)
        self.assertEqual(stable_key(42, 'input'), stable_key(42, 'input'))

    def test_source_reuse_limit_and_shortfall(self):
        jobs = []
        rejects = self.run_fill(self.args(target_per_class=3, max_source_reuse=1), jobs)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(rejects['REMAINING_SHORTFALL'], 2)

    def test_source_hash_limit_is_shared_across_category_plans(self):
        other = self.validator().validate(self.job())
        jobs = [{**other, 'category': 'toy'}]
        rejects = self.run_fill(self.args(max_source_reuse=1), jobs)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(rejects['REMAINING_SHORTFALL'], 2)

    def test_normal_capture_limit_and_existing_job_preservation(self):
        jobs = [self.validator().validate(self.job())]
        original = jobs[0]
        self.normal = {self.capture: self.normal[self.capture]}
        rejects = self.run_fill(self.args(target_per_class=3), jobs)
        self.assertEqual(jobs, [original])
        self.assertEqual(rejects['REMAINING_SHORTFALL'], 2)

    def test_plan_counts_available_capacity_without_overwriting_jobs(self):
        job = self.validator().validate(self.job())
        records = plan([job], ['eraser'], {'eraser': self.normal}, {'eraser': [self.source_row()]},
                       self.args(target_per_class=4, max_source_reuse=1))
        self.assertEqual(records[0]['validated'], 1)
        self.assertEqual(records[0]['capacity_shortfall_min'], 3)
        self.assertEqual(records[0]['additional_jobs_upper_bound'], 0)

    def test_parser_dry_run_and_tier_options(self):
        opts = parse(['fill', '--dataset', str(self.data), '--research-root', str(self.root/'research'),
                      '--output', str(self.root/'out'), '--target-per-class', '300', '--dry-run', '--resume'])
        self.assertTrue(opts.dry_run and opts.resume)
        self.assertEqual(opts.target_per_class, 300)

    def test_dry_run_reuses_only_matching_validation_receipt(self):
        manifest = self.root / 'manifest.jsonl'
        receipt = self.root / 'validate_execution.json'
        write_jobs(manifest, [self.job()])
        write_json(receipt, {'manifest_sha256': file_sha(manifest), 'rejected_records': 0,
                             'dataset_root': str(self.data), 'split_sha256': None})
        self.assertTrue(reusable_validation(receipt, manifest, self.data, SplitIndex()))
        write_jobs(manifest, [self.job(seed=17)])
        self.assertFalse(reusable_validation(receipt, manifest, self.data, SplitIndex()))


if __name__ == '__main__':
    unittest.main()
