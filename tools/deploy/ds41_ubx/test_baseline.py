"""Check the worker plan on CPU without invoking the platform launcher."""
import json
import os
import shlex
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import launch


def options(role):
    args = launch.worker_options(role)
    return {arg.partition("=")[0]: arg.partition("=")[2] if "=" in arg else val
            for arg, val in zip(args, args[1:] + [""]) if arg.startswith("--")}


class TestBaseline(unittest.TestCase):
    def test_worker_plan(self):
        command = """set -e
source ./baseline.sh
python3 -c 'import os,json;print(json.dumps(dict(os.environ)))'
"""
        result = subprocess.check_output(
            ["bash", "-c", command], cwd=Path(__file__).resolve().parent,
            env={"PATH": os.environ["PATH"]}, text=True)
        env = json.loads(result)
        entry = Path(__file__).with_name("entry.sh")
        for line in entry.read_text().splitlines():
            if line.startswith("export PD_"):
                env.update(item.split("=", 1) for item in shlex.split(line)[1:])
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(len(launch.read_worker_config()), 3)
            p, d = options("prefill"), options("decode")
            self.assertEqual(p["--prefill-context-parallel-size"], "4")
            self.assertEqual(p["--max-num-batched-tokens"], "16384")
            self.assertEqual(p["--num-gpu-blocks-override"], "4096")
            self.assertFalse(json.loads(p["--additional-config"])["enable_prefill_mc2"])
            self.assertEqual(d["--tensor-parallel-size"], "8")
            self.assertEqual(d["--num-gpu-blocks-override"], "65000")
            self.assertEqual(json.loads(d["--speculative-config"])["num_speculative_tokens"], 7)
            self.assertEqual(json.loads(d["--compilation-config"])["cudagraph_capture_sizes"],
                             list(range(8, 65, 8)))
            self.assertEqual(os.environ["PD_PREFILL_COMPUTE_SLOTS"], "1")
