"""R13 fixture and engine-double tests. Actual-model evidence lives in experiment outputs."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from fiveview.r12 import write_jobs
from fiveview.r12_validation import CONFIG, READY, SCHEMA, VISIBILITY, mask_digest
from fiveview.r13.__main__ import generation_identity, process_job, reporting, run
from fiveview.r13.engine import Editor, resource_allowed
from fiveview.r13.jobs import load_manifest, prepare, select
from fiveview.r13.store import Store, audit_folder, pixels
from fiveview.roi import file_sha


def save(path, array):
    path.parent.mkdir(exist_ok=True, parents=True)
    Image.fromarray(array).save(path)


class EngineDouble:
    def __init__(self, *, failures=0):
        self.n = 0
        self.failures = failures
        self.loads = 1

    def edit(self, prepared, job, identity, event, timings):
        self.n += 1
        if self.n <= self.failures:
            raise RuntimeError('engine double fault')
        result = prepared.original.copy()
        result[prepared.mask] = 180
        timings.update(diffusion=0, model_loading=0, postprocess=0)
        return result, 4

    def close(self):
        pass


class R13Tests(unittest.TestCase):
    def setUp(self):
        env = TemporaryDirectory()
        self.addCleanup(env.cleanup)
        self.root = Path(env.name)
        self.data = self.root / 'data'
        self.output = self.root / 'output'
        self.output.mkdir()
        self.store = Store(self.output)
        self.manifest = self.root / 'input.jsonl'
        guide = self.root / 'guide.png'
        self.mask = np.zeros((1024, 1024), dtype=bool)
        self.mask[496:520, 496:520] = True
        image = np.zeros((1024, 1024, 3), dtype=np.uint8)
        paths = {f'C{i}': f'eraser/OK/S0001/eraser_0001_OK_C{i}_20231021130235.jpg'
                 for i in range(1, 6)}
        for path in paths.values():
            save(self.data / path, image)
        source = 'eraser/NG/HS/S0007/eraser_0007_NG_HS_C2_20231023093100.png'
        save(self.data / source, self.mask.astype('uint8') * 255)
        save(guide, self.mask.astype('uint8') * 255)
        self.job = dict(job_id='a' * 24, schema_version=SCHEMA, generation_config=CONFIG,
                        visibility_status=VISIBILITY, validation_status=READY, category='eraser',
                        defect_type='HS', target_view='C2', evidence_level='A', seed=42,
                        split_status='UNFILTERED_EXPLORATORY', mask_area=int(self.mask.sum()),
                        normal_capture_id='eraser/OK/OK/S0001/20231021130235',
                        normal_images=paths,
                        normal_image_hashes={v: file_sha(self.data / p) for v, p in paths.items()},
                        source_ng_mask=source, source_ng_mask_sha256=file_sha(self.data / source),
                        guidance_mask=str(guide), guidance_mask_sha256=file_sha(guide),
                        guidance_pixel_sha256=mask_digest(self.mask), crop=[384, 384, 640, 640])
        self.args = SimpleNamespace(dataset=self.data.resolve(), output=self.output,
                                    manifest=self.manifest, worker_id='fixture', max_retries=1)
        self.policy = {'normal': 'a photo of a {category}', 'edit': '{normal} with a visible {phrase}',
                       'detailed': '{edit}', 'defects': {'HS': {
                           'phrase': 'scratch', 'token': 'scratch', 'status': 'FIXTURE',
                           'meaning': 'scratch'}}}
        self.settings = dict(storage='reference', change_threshold=2, threads=1,
                             restore_attention=True, min_available_mib=0, min_disk_mib=0)
        self.identity = self.make_identity()
        self.row = {'identity': self.identity}
        self.gid = self.identity['generation_id']
        self.events = []

    def make_identity(self, seed=None):
        return generation_identity(self.job, {'weights_fingerprint': 'fixture'}, self.policy,
                                   self.settings, seed)

    def prepare(self):
        return prepare(self.job, self.data.resolve(), self.root)

    def event(self, name, **fields):
        self.events.append((name, fields))

    def process(self, engine):
        return process_job(self.store, self.row, self.job, self.args, engine, self.event, self.settings)

    def test_wrong_manifest_duplicate_job_id_and_schema(self):
        write_jobs(self.manifest, [self.job, self.job])
        with self.assertRaisesRegex(ValueError, 'Duplicate job'):
            load_manifest(self.manifest)
        write_jobs(self.manifest, [{**self.job, 'schema_version': 'invalid'}])
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            load_manifest(self.manifest)

    def test_missing_image_and_mask(self):
        image = self.data / self.job['normal_images']['C4']
        image.unlink()
        with self.assertRaises(FileNotFoundError):
            self.prepare()
        save(image, np.zeros((1024, 1024, 3), dtype='uint8'))
        Path(self.job['guidance_mask']).unlink()
        with self.assertRaises(FileNotFoundError):
            self.prepare()

    def test_hash_mismatch(self):
        self.job['normal_image_hashes']['C1'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'Normal SHA-256'):
            self.prepare()

    def test_real_latent_disappearance(self):
        self.mask[:] = False
        self.mask[500, 500] = True
        guide = Path(self.job['guidance_mask'])
        save(guide, self.mask.astype('uint8') * 255)
        self.job.update(mask_area=1, guidance_mask_sha256=file_sha(guide),
                        guidance_pixel_sha256=mask_digest(self.mask))
        with self.assertRaisesRegex(ValueError, 'latent resolution'):
            self.prepare()

    def test_bad_and_clipped_crop(self):
        self.job['crop'] = [-1, 0, 255, 256]
        with self.assertRaisesRegex(ValueError, 'out of range'):
            self.prepare()
        self.job['crop'] = [510, 384, 766, 640]
        with self.assertRaisesRegex(ValueError, 'clips'):
            self.prepare()

    def test_pixel_change_threshold_and_outside_guard(self):
        original = self.prepare().original
        edited = original.copy()
        edited[self.mask] = 2
        self.assertEqual(pixels(original, edited, self.mask, 2)[1]['outside_changed'], 0)
        edited[0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'Outside'):
            pixels(original, edited, self.mask, 2)

    def test_generation_identity_changes_seed_and_is_reproducible(self):
        self.assertEqual(self.make_identity(), self.make_identity(42))
        self.assertNotEqual(self.make_identity(), self.make_identity(43))

    def test_duplicate_generation_id_rejected_before_counting(self):
        plan = {'plan_id': 'fixture', 'initial': [self.row, self.row], 'replacements': []}
        with self.assertRaisesRegex(ValueError, 'Duplicate generation ID'):
            reporting(self.args, plan, self.store)

    def test_atomic_publish_and_verified_reuse(self):
        engine = EngineDouble()
        self.assertEqual(self.process(engine), 'SUCCEEDED')
        first = self.store.final / self.gid / 'result.json'
        content = first.read_bytes()
        self.assertEqual(self.process(engine), 'SUCCEEDED')
        self.assertEqual(first.read_bytes(), content)
        self.assertEqual(engine.n, 1)
        names = [n for n, _ in self.events]
        self.assertLess(names.index('SAVING'), names.index('PUBLISHED'))
        self.assertLess(names.index('PUBLISHED'), names.index('SUCCEEDED'))

    def test_source_change_after_output_is_detected(self):
        self.assertEqual(self.process(EngineDouble()), 'SUCCEEDED')
        prepared = self.prepare()
        save(prepared.images['C1'], np.full((1024, 1024, 3), 9, 'uint8'))
        with self.assertRaisesRegex(ValueError, 'Normal SHA-256'):
            audit_folder(self.store.final / self.gid, self.job, prepared, self.identity)

    def test_invalid_committed_png_is_isolated_and_recreated(self):
        engine = EngineDouble()
        self.process(engine)
        image = self.store.final / self.gid / 'generated.png'
        image.write_bytes(b'truncated')
        self.assertEqual(self.process(engine), 'SUCCEEDED')
        self.assertEqual(engine.n, 2)
        self.assertTrue(next(self.store.quarantine.iterdir()).is_dir())

    def test_published_before_state_commit_recovers_without_edit(self):
        engine = EngineDouble()
        self.process(engine)
        self.store.update(self.gid, 'RUNNING', 1)
        self.assertEqual(self.process(engine), 'SUCCEEDED')
        self.assertEqual(engine.n, 1)

    def test_incomplete_stage_recovers_with_incremented_attempt(self):
        self.store.update(self.gid, 'RUNNING', 1)
        (self.store.staging / self.gid).mkdir()
        self.assertEqual(self.process(EngineDouble()), 'SUCCEEDED')
        self.assertEqual(self.store.state(self.gid)['attempts'], 2)
        self.assertTrue(any(n == 'INTERRUPTED' for n, _ in self.events))

    def test_retry_budget_and_model_input_not_invoked_on_bad_file(self):
        engine = EngineDouble(failures=3)
        self.assertEqual(self.process(engine), 'FAILED_RETRYABLE')
        self.assertEqual(self.process(engine), 'FAILED_RETRYABLE')
        self.assertEqual(engine.n, 2)
        self.job['crop'] = [0, 0, 1, 1]
        self.assertEqual(self.process(engine), 'FAILED_PERMANENT')
        self.assertEqual(engine.n, 2)

    def test_resource_block_does_not_consume_attempt(self):
        self.settings['min_available_mib'] = 10**9
        self.assertFalse(resource_allowed({'ram_available_kib': 0, 'disk_available_bytes': 0},
                                          self.settings))
        engine = EngineDouble()
        self.assertEqual(self.process(engine), 'RESOURCE_BLOCKED')
        self.assertEqual(engine.n, 0)
        self.assertEqual(self.store.state(self.gid)['attempts'], 0)

    def test_worker_publishes_completed_session_receipt(self):
        write_jobs(self.manifest, [self.job])
        self.args.__dict__.update(seed=None, selection_seed=42, categories=None, job_id=[self.job['job_id']],
                                  per_class=None, limit=None, max_replacements=0,
                                  resume=False, yield_after=None)
        self.settings['resource_interval'] = 60
        with patch('fiveview.r13.__main__.Editor', return_value=EngineDouble()), patch(
                'fiveview.r13.__main__.configure_runtime', return_value={'threads': 1}):
            self.assertEqual(run(self.args, [self.job], {}, {'weights_fingerprint': 'fixture'},
                                 self.policy, self.settings, self.event), 0)
        self.assertTrue((self.output / 'reports/last_run.json').is_file())
        self.assertEqual(sum(name == 'RUN_END' for name, _ in self.events), 1)

    def test_model_components_are_reused_in_engine(self):
        loads = []
        pipeline = SimpleNamespace(text_encoder=object(), unet=object(), vae=object())

        def factory(*args, **kwargs):
            loads.append(kwargs)
            return SimpleNamespace(pipeline=pipeline)

        model = dict(source=self.root, weights=self.root, clip_weights=self.root, variant='fp16')
        cfg = dict(reload_each_job=False)
        editor = Editor(model, cfg, self.event, factory)
        first, _ = editor.get()
        again, seconds = editor.get()
        self.assertIs(first, again)
        self.assertEqual(len(loads), 1)
        self.assertEqual(seconds, 0)
        self.assertTrue(loads[0]['use_clip_loss'])
        self.assertFalse(loads[0]['release_text_encoder'])

    def test_editor_passes_each_prompt_mask_and_seed_without_carryover(self):
        seen = []

        def tokenizer(text, add_special_tokens=True):
            ids = [6 if word == 'scratch' else 7 for word in text.split()]
            return {'input_ids': [0, *ids, 1] if add_special_tokens else ids}

        def edit(image, mask, **settings):
            seen.append((settings['seed'], settings['prompt'], mask.copy()))
            return image.copy()

        fake = SimpleNamespace(pipeline=SimpleNamespace(tokenizer=tokenizer), edit=edit)
        editor = Editor({}, {'restore_attention': True, 'reload_each_job': False}, self.event)
        editor.editor = fake
        a = self.prepare()
        first = self.make_identity(42)
        second = self.make_identity(99)
        second['prompt']['edit'] = 'another scratch'
        b = type(a)(a.images, a.original, np.roll(a.mask, 8, axis=0))
        for item, identity in ((a, first), (b, second), (a, first)):
            editor.edit(item, self.job, identity, self.event, {})
        self.assertEqual([row[0] for row in seen], [42, 99, 42])
        self.assertEqual(seen[0][1], seen[2][1])
        self.assertNotEqual(seen[0][1], seen[1][1])
        self.assertTrue(np.array_equal(seen[0][2], seen[2][2]))
        self.assertFalse(np.array_equal(seen[0][2], seen[1][2]))

    def test_round_robin_and_seed_reproducibility(self):
        pool = [dict(self.job, job_id=str(i) * 24, category=c, normal_capture_id=str(i))
                for c in ('eraser', 'mint') for i in range(3)]
        chosen = select(pool, 42, 2)
        self.assertEqual([j['category'] for j in chosen], ['eraser', 'mint', 'eraser', 'mint'])
        self.assertEqual(Counter(j['category'] for j in chosen), {'eraser': 2, 'mint': 2})
        self.assertEqual(chosen, select(list(reversed(pool)), 42, 2))
