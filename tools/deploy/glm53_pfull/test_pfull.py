"""CPU validation of the single-node pfull plan and archived measurements."""
import csv
import json
from pathlib import Path
from statistics import mean
import unittest

import bench
import launch
import proxy_fair


def option(proc, name):
    args = proc['argv']
    return args[args.index('--' + name) + 1]


class TestPfull(unittest.TestCase):
    def setUp(self):
        self.plan = launch.make_plan(
            dict(GLM_PD_ROLE='local', GLM_NODE_IP='192.0.2.1', LOCAL_MODEL_PATH='/models/glm'),
            dict(num_hidden_layers=78),
        )
        self.p, self.d, self.proxy = self.plan['processes']

    def test_layout(self):
        self.assertEqual(self.plan['topology']['D'], dict(dp=1, tp=8, ep=False))
        self.assertEqual(self.p['env']['VLLM_PP_LAYER_PARTITION'], '39,39')
        for engine, batch in ((self.p, '8192'), (self.d, '384')):
            self.assertEqual(option(engine, 'max-num-batched-tokens'), batch)
            self.assertEqual(option(engine, 'max-model-len'), '135000')
            self.assertEqual(option(engine, 'max-num-seqs'), '32')
            kv = json.loads(option(engine, 'kv-transfer-config'))
            self.assertEqual(kv['kv_connector_module_path'], 'pd_pcie_connector')
        self.assertNotIn('--enable-expert-parallel', self.d['argv'])
        self.assertFalse(json.loads(option(self.p, 'additional-config'))['enable_pcp_o_proj_weight_sharding'])

    def test_decode(self):
        spec = json.loads(option(self.d, 'speculative-config'))
        self.assertEqual((spec['num_speculative_tokens'], spec['draft_sample_method']), (5, 'probabilistic'))
        cfg = json.loads(option(self.d, 'compilation-config'))
        self.assertEqual(cfg['decode_cudagraph_capture_request_sizes'], list(range(1, 9)))
        self.assertEqual(cfg['prefill_cudagraph_capture_token_sizes'], list(range(6, 49, 6)))
        self.assertTrue(json.loads(option(self.d, 'additional-config'))['ascend_compilation_config']['enable_static_kernel'])
        self.assertTrue(self.d['env']['PYTHONPATH'].startswith(str(launch.HERE / 'bootstrap') + ':'))
        self.assertNotIn(str(launch.HERE / 'bootstrap'), self.p['env']['PYTHONPATH'])

    def test_prefill_only(self):
        original = dict(stream=True, max_tokens=256, min_tokens=32)
        prefill = proxy_fair.build_prefill_request(original)
        self.assertEqual(prefill['max_tokens'], 1)
        self.assertEqual(prefill['min_tokens'], 1)
        self.assertFalse(prefill['stream'])
        self.assertEqual(original['max_tokens'], 256)

    def test_baseline(self):
        with Path(__file__).with_name('baseline.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 12)
        for c, target in zip([1, 2, 4, 8], [124.69, 115.26, 99.01, 88.74]):
            runs = [r for r in rows if int(r['concurrency']) == c]
            self.assertEqual(len(runs), 3)
            self.assertTrue(all(int(r['successful']) == 28 for r in runs))
            self.assertAlmostEqual(mean(float(r['decode_token_per_seconds_mean']) for r in runs), target, places=2)
        plan = bench.build_rounds('test', [1, 2, 4, 8], 1, 3)
        self.assertEqual(len(set(r['cache_salt'] for r in plan)), 16)
