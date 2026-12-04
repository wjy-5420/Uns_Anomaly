import unittest

import numpy as np
from PIL import Image
import torch

from fiveview.anomalyany_batch import SampleAttention
from fiveview.anomalyany_cpu import clip_guidance, composite_edit


class BatchAttentionTests(unittest.TestCase):
    def test_clip_telemetry_preserves_loss_graph(self):
        class Loss:
            def global_clip_loss(self, pixels, prompt):
                return pixels.square().sum()

        latent = torch.tensor([2.0], requires_grad=True)
        events = []
        loss = clip_guidance(Loss(), latent * 2, 'prompt', latent, 3,
                             torch.tensor(1), events.append)
        self.assertEqual(torch.autograd.grad(loss, latent)[0].item(), 16)
        self.assertEqual(events[0]['step'], 3)
        self.assertEqual(events[0]['timestep'], 1)
        self.assertAlmostEqual(events[0]['latent_update_l2'], .2 * .0197 * 16)

    def test_cfg_indexing_keeps_only_the_selected_samples_heads(self):
        class Store:
            def get_average_attention(self):
                # Two heads per sample with all unconditional rows first.
                return {'mid_cross': [torch.arange(12).reshape(12, 1, 1)]}

        store = Store()
        self.assertEqual(
            SampleAttention(store, 1, 3).get_average_attention()['mid_cross'][0].flatten().tolist(),
            [2, 3, 8, 9],
        )

    def test_composite_preserves_original_pixels_outside_each_mask(self):
        image = np.full((4, 6, 3), 100, np.uint8)
        generated = Image.new('RGB', (2, 2), (200, 30, 10))
        for column in (1, 4):
            mask = np.zeros(image.shape[:2], bool)
            mask[:, column] = True
            result = composite_edit(image, mask, generated)
            np.testing.assert_array_equal(result[~mask], image[~mask])
            np.testing.assert_array_equal(result[mask], np.tile([200, 30, 10], (4, 1)))


class CudaOomRetryTests(unittest.TestCase):
    def test_adapter_remaps_retry_local_trace_indices(self):
        from contextlib import nullcontext
        from unittest.mock import Mock, patch

        from fiveview.anomalyany_cpu import AnomalyAnyCPU

        editor = AnomalyAnyCPU.__new__(AnomalyAnyCPU)
        editor.device = torch.device('cuda:0')

        def edit(chunk, trace_clip, **options):
            if len(chunk) > 1:
                raise torch.cuda.OutOfMemoryError('Injected two-sample error')
            trace_clip(0, {'seed': chunk[0]})
            return list(chunk)

        editor.edit_batch = edit
        trace = Mock()
        with patch('torch.cuda.device', return_value=nullcontext()), patch('torch.cuda.empty_cache'):
            self.assertEqual(editor.edit_batch_with_retry((42, 43), trace_clip=trace), [42, 43])
        self.assertEqual([value.args for value in trace.call_args_list],
                         [(0, {'seed': 42}), (1, {'seed': 43})])

    def test_split_preserves_order_seed_and_releases_failed_attempt(self):
        import weakref

        from fiveview.anomalyany_batch import split_on_cuda_oom

        samples = tuple(('view-' + str(i), 42 + i) for i in range(5))
        transient = []
        log = []

        def direct(chunk, offset):
            return [(name, int(torch.randint(10000, (), generator=torch.Generator().manual_seed(seed))))
                    for name, seed in chunk]

        def constrained(chunk, offset):
            if len(chunk) > 2:
                buffer = torch.zeros(16)
                transient.append(weakref.ref(buffer))
                raise torch.cuda.OutOfMemoryError('Injected CUDA allocator error')
            return direct(chunk, offset)

        def release_cache():
            self.assertIsNone(transient[-1]())

        recovered = split_on_cuda_oom(samples, constrained, release_cache, log.append)
        expected = direct(samples[:2], 0) + direct(samples[2:3], 2) + direct(samples[3:], 3)
        self.assertEqual(recovered, expected)
        self.assertEqual(len({name for name, _ in recovered}), 5)
        self.assertEqual([(r['offset'], r['size'], r['status']) for r in log],
                         [(0, 5, 'oom'), (0, 2, 'ok'), (2, 3, 'oom'), (2, 1, 'ok'), (3, 2, 'ok')])

    def test_rethrows_unrecoverable_errors_without_publishing_partial_results(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from fiveview.anomalyany_batch import split_on_cuda_oom

        def constrained(chunk, offset):
            if len(chunk) > 1 or offset == 1:
                raise torch.cuda.OutOfMemoryError('Injected singleton error')
            return [chunk[0]]

        with TemporaryDirectory() as directory:
            output = Path(directory) / 'published.txt'
            with self.assertRaisesRegex(torch.cuda.OutOfMemoryError, 'Injected singleton'):
                result = split_on_cuda_oom(('first', 'second'), constrained, lambda: None)
                output.write_text('\n'.join(result))
            self.assertEqual(list(Path(directory).iterdir()), [])

        def other_error(chunk, offset):
            raise RuntimeError('other failure')

        with self.assertRaisesRegex(RuntimeError, 'other failure'):
            split_on_cuda_oom(('first', 'second'), other_error,
                              lambda: self.fail('Non-OOM must not split'))
