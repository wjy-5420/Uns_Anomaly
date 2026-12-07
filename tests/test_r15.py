import tempfile
import tomllib
import unittest
from pathlib import Path
from fiveview.r15.__main__ import recommend, blockers, write_config


class ProvisionTests(unittest.TestCase):
    def test_cpu_policy(self):
        self.assertEqual(recommend({'affinity':list(range(16)), 'cpu_quota':2.5}), 2)
        self.assertEqual(recommend({'affinity':[0], 'cpu_quota':.5}), 1)
        self.assertEqual(recommend({'affinity':list(range(16)), 'cpu_quota':None}), 4)

    def test_resource_blockers(self):
        sample = dict(affinity=[0,1], cpu_quota=None, ram_available_kib=7400*1024,
                      disk_available_bytes=1024**3)
        self.assertEqual(blockers(sample, {'threads':2}), [])
        sample['ram_available_kib'] -= 1
        sample['disk_available_bytes'] -= 1
        self.assertEqual(blockers(sample, {'threads':4}),
                         ['MODEL_RAM_LOW','DISK_LOW','THREADS_ABOVE_INITIAL_POLICY'])

    def test_config_roundtrip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'worker.toml'
            model = {'source':Path('/tmp/한글 space'), 'variant':'fp16'}
            execution = {'threads':2, 'trim_heap':True}
            write_config(path, model, execution)
            self.assertEqual(tomllib.loads(path.read_text()),
                             {'model':{'source':str(model['source']), 'variant':'fp16'}, 'execution':execution})
            with self.assertRaises(FileExistsError):
                write_config(path, model, execution)
