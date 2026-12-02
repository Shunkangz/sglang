"""The stage table against the source.

The first test checks this checkout. The others copy the files the check reads,
make one change the table would not follow, and expect the check to name it.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import ast
import os
import tempfile
import unittest

from sglang.srt.live_update import table_check
from sglang.srt.live_update.recorder import SCHED

ROOT = table_check.package_root()
NEW_LOADER = """\
from sglang.srt.model_loader.loader import DefaultModelLoader


class StreamingModelLoader(DefaultModelLoader):
    def load_model(self, *, model_config, device_config):
        return None
"""


class TestStageTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = {}
        for path in table_check.source_files(ROOT):
            with open(os.path.join(ROOT, path)) as f:
                cls.files[path] = f.read()

    def check_with(self, path, old, new, count=1):
        """The problems the check finds after one edit to a copy of the files.
        `old=None` writes `new` as a new file. `count=None` replaces every
        occurrence of `old`."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        files = dict(self.files)
        if old is None:
            files[path] = new
        else:
            n = files[path].count(old)
            self.assertTrue(n >= 1 if count is None else n == count, old)
            files[path] = files[path].replace(old, new)
        for name, text in files.items():
            full = os.path.join(tmp.name, name)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w") as f:
                f.write(text)
        return table_check.check(tmp.name)

    def test_the_table_matches_this_checkout(self):
        self.assertEqual(table_check.check(ROOT), [])

    def test_a_renamed_marker(self):
        problems = self.check_with(
            SCHED, "init_all_cuda_graphs", "capture_all_cuda_graphs", count=None
        )
        self.assertIn(
            f"{SCHED}::Scheduler.init_all_cuda_graphs (graphs) no longer exists: "
            "find where that work moved and update STAGE_MARKERS",
            problems,
        )
        self.assertTrue(
            any(p.startswith("Scheduler.init_model_worker calls [") for p in problems),
            problems,
        )

    def test_a_new_step_after_capture(self):
        problems = self.check_with(
            SCHED,
            "        self.init_all_cuda_graphs()\n",
            "        self.init_all_cuda_graphs()\n"
            "        self.tp_worker.model_runner.resize_after_capture()\n",
        )
        self.assertEqual(len(problems), 1, problems)
        self.assertTrue(
            problems[0].startswith(
                "new step in Scheduler.init_model_worker: "
                "tp_worker.model_runner.resize_after_capture (post_capture). "
                "a live update does not run it again."
            ),
            problems,
        )

    def test_a_new_step_in_a_live_stage(self):
        problems = self.check_with(
            SCHED,
            '        """Capture cuda graphs for all workers."""\n',
            '        """Capture cuda graphs for all workers."""\n'
            "        self.tp_worker.warm_up_kernels()\n",
        )
        self.assertEqual(
            problems,
            [
                "new step in Scheduler.init_all_cuda_graphs: tp_worker.warm_up_kernels "
                "(graphs). it runs again in every Model Forward update. Can it run "
                "twice? Then add it to REVIEWED_STEPS"
            ],
        )

    def test_the_serve_row_follows_the_supervisor(self):
        problems = self.check_with(
            SCHED, "_dispatch_event_loop_once", "_run_event_loop_once", count=None
        )
        self.assertIn(
            "the serve row names _dispatch_event_loop_once, but dispatch_event_loop "
            "enters ['_run_event_loop_once']: serve must be the function a Runtime "
            "update enters again",
            problems,
        )

    def test_a_new_loader_needs_a_weights_row(self):
        path = "srt/model_loader/streaming_loader.py"
        self.assertEqual(
            self.check_with(path, None, NEW_LOADER),
            [
                f"{path}: StreamingModelLoader.load_model does not open the weights "
                f"stage: add ({path!r}, 'StreamingModelLoader.load_model'): "
                "'weights' to STAGE_MARKERS"
            ],
        )

    def test_steps_are_the_calls_made_as_statements(self):
        fn = ast.parse(
            "def f(self):\n"
            "    tic = time.perf_counter()\n"
            "    self.a()\n"
            "    x = b(c())\n"
            "    if d():\n"
            "        with self.e():\n"
            "            self.g.h()\n"
            "    try:\n"
            "        return i()\n"
            "    finally:\n"
            "        logger.info('done')\n"
            "    def nested():\n"
            "        j()\n"
        ).body[0]
        self.assertEqual(table_check.steps(fn), ["a", "b", "e", "g.h", "i"])


if __name__ == "__main__":
    unittest.main()
