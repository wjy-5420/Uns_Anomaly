"""Local production tests using real R12 validation and an R13 editor double."""
from collections import Counter
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from fiveview.r12 import read_jobs, save_mask, stable_key, write_csv, write_jobs
from fiveview.r12_validation import CONFIG, ORIGINAL, READY, SCHEMA, VISIBILITY, capture_key, mask_digest
from fiveview.r13.store import durable_json, read_json
from fiveview.r15 import local_run
from fiveview.r15.local_candidates import (EVIDENCE, FEATURES, PARTITION, TARGET, load_candidates,
                                          prepare_candidates, source_image, workspace_inventory)
from fiveview.r15.local_exchange import checksums, export, merge, package
from fiveview.roi import file_sha
from fiveview.synthetic_dataset import append, audit, materialize
from fiveview.types import VIEWS

from test_r12 import put
from test_r13 import EngineDouble


class LocalProductionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dataset = self.root / 'dataset'
        self.bundle = self.root / 'inputs'
        self.bundle.mkdir()
        self.jobs = [self.fixture(item, n) for n, item in enumerate(('eraser', 'mounts', 'switch'), 1)]
        self.features = [self.feature(job) for job in self.jobs]
        write_jobs(self.bundle / 'baseline.jsonl', self.jobs)
        write_csv(self.bundle / FEATURES, self.features)
        durable_json(self.bundle / EVIDENCE, {'hotspots': [], 'single': []})
        durable_json(self.bundle / 'inputs.json', {'schema': 'r15.inputs.v1',
                     'files': {n: file_sha(self.bundle / n) for n in ('baseline.jsonl', FEATURES, EVIDENCE)}})

    def fixture(self, category, serial, *, source_serial=None):
        scene = np.zeros((1024, 1024, 3), np.uint8)
        scene[180:820, 180:820] = 185
        scene[300:350, 300:350] = 60 + serial * 10
        normals = {}
        for view in VIEWS:
            rel = f'{category}/OK/S{serial:04}/{category}_{serial:04}_OK_{view}_20231021130235.jpg'
            put(self.dataset, rel, scene)
            normals[view] = rel
        source_serial = source_serial or serial + 100
        source = f'{category}/NG/HS/S{source_serial:04}/{category}_{source_serial:04}_NG_HS_C2_20231023093100.png'
        put(self.dataset, str(Path(source).with_suffix('.jpg')), scene)
        mask = np.zeros(scene.shape[:2], bool)
        mask[496:521, 496:521] = True
        save_mask(self.dataset / source, mask)
        guide = self.bundle / 'scratch.png'
        save_mask(guide, mask)
        digest = file_sha(guide)
        guide.replace(self.bundle / f'{digest}.png')
        return {'job_id': f'{serial:024x}', 'category': category, 'schema_version': SCHEMA,
                'target_view': 'C2', 'defect_type': 'HS', 'normal_capture_id': capture_key(normals['C2'])[0],
                'normal_images': normals, 'normal_image_hashes': {v: file_sha(self.dataset / p) for v, p in normals.items()},
                'source_ng_mask': source, 'source_ng_mask_sha256': file_sha(self.dataset / source),
                'guidance_mask': f'{digest}.png', 'guidance_mask_sha256': digest,
                'guidance_pixel_sha256': mask_digest(mask), 'mask_area': int(mask.sum()),
                'validation_status': READY, 'split_status': 'UNFILTERED_EXPLORATORY', 'evidence_level': 'A',
                'generation_config': CONFIG, 'visibility_status': VISIBILITY, 'origin': 'fixture',
                'crop': [384, 384, 640, 640], 'seed': 42, 'augmentation': ORIGINAL}

    def feature(self, job):
        return {'source': job['source_ng_mask'], 'category': job['category'], 'view': 'C2',
                'defect_type': 'HS', 'sha256': job['source_ng_mask_sha256'], 'width': 1024, 'height': 1024,
                'bbox_width': 25, 'bbox_height': 25, 'area': job['mask_area'], 'product': 101,
                'capture': '20231023093100', 'center_x': 508, 'center_y': 508}

    def config(self, worker='1'):
        output = self.root / f'run-{worker}'
        output.mkdir(exist_ok=True)
        policy = {'normal': '{category}', 'edit': '{normal} {phrase}', 'detailed': '{edit}',
                  'defects': {'HS': {'phrase': 'scratch', 'token': 'scratch', 'meaning': 'scratch', 'status': 'FIXTURE'}}}
        settings = dict(storage='reference', change_threshold=2, threads=1, restore_attention=True,
                        min_available_mib=0, min_model_available_mib=0, min_disk_mib=0, resource_interval=60)
        return SimpleNamespace(worker=worker, categories=PARTITION[worker], output=output,
                               dataset=self.dataset, bundle=self.bundle, split=None, policy=policy,
                               execution=settings, model={})

    def model(self):
        components = {'fixture': 'a' * 64}
        return {'code_fingerprint': 'd' * 64, 'weights_fingerprint': stable_key(components),
                'component_hashes': components}

    def run_jobs(self, config, *, limit=1, engine=None):
        engine = engine or EngineDouble()
        engine.editor = object()
        with patch.object(local_run, 'configure_runtime'):
            return local_run.produce(config, local_run.pin_run(config, self.model()), workspace_inventory(config),
                                     lambda: False, limit=limit, editor_factory=lambda *_: engine)

    def test_assignments_targets_and_access_boundary(self):
        groups = Counter(item for items in PARTITION.values() for item in items)
        self.assertEqual(len(groups), 30)
        self.assertEqual(set(groups.values()), {1})
        self.assertEqual([len(items) * TARGET for items in PARTITION.values()], [2000, 2000, 2000])
        config = self.config()
        write_jobs(config.output / 'job_manifest.jsonl', [self.jobs[1]])
        with self.assertRaisesRegex(ValueError, 'outside worker assignment'):
            load_candidates(config)

    def test_validated_baseline_and_actual_r12_fill(self):
        config = self.config()
        self.fixture('eraser', 8, source_serial=101)
        data = workspace_inventory(config)
        jobs, stats = prepare_candidates(config, data, dict.fromkeys(config.categories, 2))
        self.assertEqual(len(jobs), 2)
        self.assertEqual(stats['eraser']['existing'], 1)
        self.assertEqual(stats['eraser']['augmented_this_pass'], 1)
        self.assertEqual(stats['eraser']['valid'], 2)
        self.assertEqual(len({job['normal_capture_id'] for job in jobs}), 2)
        self.assertEqual(jobs[0]['evidence_level'], 'A')
        self.assertEqual(jobs[1]['evidence_level'], 'C')

    def test_retry_resume_and_replace_failed_candidate(self):
        config = self.config()
        self.fixture('eraser', 8, source_serial=101)
        first = EngineDouble(failures=2)
        self.assertEqual(self.run_jobs(config, engine=first)['passed'], 0)
        self.assertEqual(first.n, 1)
        second = EngineDouble(failures=1)
        self.assertEqual(self.run_jobs(config, engine=second, limit=2)['passed'], 1)
        self.assertEqual(second.n, 2)
        status = local_run.checkpoint_status(config)
        self.assertEqual(status['totals']['target'], 2000)
        self.assertEqual(status['totals']['failed'], 1)
        self.assertEqual(status['totals']['replacements'], 1)
        self.assertEqual(status['progress'], 1 / 2000)
        resumed = EngineDouble()
        self.assertEqual(self.run_jobs(config, engine=resumed)['passed'], 1)
        self.assertEqual(resumed.n, 0)

    def test_exchange_materialization_duplicate_and_training_gate(self):
        packages = []
        for worker in PARTITION:
            config = self.config(worker)
            self.assertEqual(self.run_jobs(config)['passed'], 1)
            dest = self.root / f'package-{worker}'
            package(config, read_json(config.output / 'run_manifest.json'), workspace_inventory(config), dest,
                    partial=True, materialized=worker == '2')
            packages.append(dest)
        final = self.root / 'synthetic'
        self.assertEqual(materialize(packages[0], self.dataset, final)['products'], 1)
        prior, _ = audit(final, self.dataset)
        path = final / prior[0]['views']['C1']['path']
        inode = path.stat()
        self.assertTrue(os.path.samestat(inode, (self.dataset / prior[0]['views']['C1']['source_relative_path']).stat()))
        addition = self.root / 'addition'
        self.assertEqual(materialize(packages[2], self.dataset, addition, final)['products'], 1)
        incoming, _ = audit(addition, self.dataset)
        self.assertEqual(incoming[0]['product_id'], 'product_000002')
        first_manifest = (final / 'dataset_manifest.jsonl').read_bytes()
        with patch('fiveview.synthetic_dataset.write_manifests', side_effect=RuntimeError('fixture interruption')):
            with self.assertRaisesRegex(RuntimeError, 'fixture interruption'):
                append(addition, self.dataset, final)
        self.assertEqual((final / 'dataset_manifest.jsonl').read_bytes(), first_manifest)
        self.assertEqual(append(addition, self.dataset, final)['images'], 10)
        self.assertEqual(audit(final, self.dataset)[0], prior + incoming)
        self.assertTrue(os.path.samestat(inode, path.stat()))
        with self.assertRaisesRegex(ValueError, 'only empty categories'):
            append(addition, self.dataset, final)
        merged = self.root / 'merged'
        self.assertEqual(merge(packages, self.dataset, merged)['products'], 3)
        for mode in ('reference', 'materialized'):
            dest = self.root / mode
            report = export(merged, self.dataset, dest, mode=mode, use='exploratory', partial=True)
            self.assertEqual((report['views'], report['generated_images'], report['normal_images']), (15, 3, 12))
            for row in read_jobs(dest / 'manifest.jsonl'):
                for camera, view in row['views'].items():
                    root = dest if view['root'] == 'export' else self.dataset
                    self.assertEqual(file_sha(root / view['path']), view['sha256'])
                    if camera != row['defect_view']:
                        self.assertEqual(view['sha256'], row['hashes']['normal'][camera])
        with self.assertRaisesRegex(ValueError, 'official split'):
            export(merged, self.dataset, self.root / 'blocked', mode='reference', use='training', partial=True)
        split = self.root / 'split.json'
        row = read_jobs(merged / 'results.jsonl')[0]
        images = {p: 'train' for p in row['job']['normal_images'].values()}
        images[source_image(row['job'])] = 'test'
        durable_json(split, {'authority': 'OFFICIAL_REAL_IAD', 'provenance': 'fixture', 'images': images})
        approvals = self.root / 'approvals.jsonl'
        write_jobs(approvals, [{'generation_id': row['generation_id'], 'generated_sha256': row['files']['generated.png'],
                               'reviewer': 'fixture reviewer', 'quality_status': 'QUALITY_ACCEPTED',
                               'training_approval': 'APPROVED'}])
        with self.assertRaisesRegex(ValueError, 'Ineligible training split'):
            export(merged, self.dataset, self.root / 'blocked', mode='reference', use='training', partial=True,
                   split_path=split, approvals_path=approvals)
        self.assertFalse((self.root / 'blocked').exists())
        images[source_image(row['job'])] = 'train'
        durable_json(split, {'authority': 'OFFICIAL_REAL_IAD', 'provenance': 'fixture', 'images': images})
        self.assertEqual(export(merged, self.dataset, self.root / 'approved', mode='reference',
                                use='training', partial=True, split_path=split, approvals_path=approvals)['products'], 1)
        path = packages[0] / 'results.jsonl'
        original = read_jobs(path)
        write_jobs(path, original * 2)
        durable_json(packages[0] / 'sha256.json', checksums(packages[0], {'sha256.json'}))
        duplicate = self.root / 'duplicate'
        self.assertEqual(merge(packages, self.dataset, duplicate)['quarantined'], 1)
        self.assertIn('Duplicate', read_jobs(duplicate / 'quarantine.jsonl')[0]['reason'])
        (packages[0] / 'results' / original[0]['generation_id'] / 'generated.png').write_bytes(b'tampered')
        damaged = self.root / 'damaged'
        self.assertEqual(merge(packages, self.dataset, damaged)['products'], 2)
        self.assertTrue(all('SHA-256' in record['reason'] for record in read_jobs(damaged / 'quarantine.jsonl')))
