"""SyncCensus counts synchronizing CUDA calls by call site."""

import json
import os
import tempfile
import unittest

import torch

from sglang.srt.debug_utils.sync_census import SyncCensus, no_host_sync
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestSyncCensus(CustomTestCase):
    def test_counts_syncs_by_call_site_inside_the_window(self):
        x = torch.ones(4, device="cuda")
        with tempfile.TemporaryDirectory() as out:
            census = SyncCensus(out, path_filter=os.path.basename(__file__))
            census.start(dump_interval_s=None)
            try:
                x.sum().item()  # before the window opens: not counted
                open(os.path.join(out, "ON"), "w").close()
                for _ in range(2):
                    x.sum().item()
            finally:
                census.stop()
            with open(os.path.join(out, f"census_{os.getpid()}.json")) as f:
                counts = json.load(f)
        self.assertEqual(list(counts.values()), [2])
        (site,) = counts
        self.assertIn("test_counts_syncs_by_call_site_inside_the_window", site)
        self.assertEqual(torch.cuda.get_sync_debug_mode(), 0)

    def test_no_host_sync_raises_on_a_sync_and_restores_the_mode(self):
        x = torch.ones(4, device="cuda")
        with self.assertRaises(RuntimeError), no_host_sync():
            x.sum().item()
        self.assertEqual(torch.cuda.get_sync_debug_mode(), 0)
        x.sum().item()


if __name__ == "__main__":
    unittest.main()
