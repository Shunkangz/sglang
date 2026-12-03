"""Draft live update: the differ, the stage recorder, the planner and the swap.

Everything runs on a small engine written to a temporary directory. Its startup
has the shape of the scheduler's: a weight load, a graph capture, steps after
the capture, the rest of init, and a serving loop that calls a forward function.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import importlib.util
import os
import sys
import tempfile
import unittest

from sglang.srt.live_update import differ, plan, swap
from sglang.srt.live_update.recorder import StageRecorder

ENGINE = """\
TABLE = {}


def helper(x):
    return x + 1


def shared(x):
    return x * 2


def load():
    return helper(1)


def layer(x):
    return helper(x) + (lambda v: v)(0)


def capture():
    return layer(1)


def forward(x):
    return layer(x) + shared(x)


def policy(x):
    return shared(x)


def after_capture():
    return 0


def unused():
    return 0


class Sched:
    def init_worker(self):
        load()
        capture()
        after_capture()

    def init_rest(self):
        TABLE["policy"] = policy
        self.callback = self.make_callback()

    def make_callback(self):
        def callback(x):
            return x + 10

        return callback

    def loop(self, steps):
        out = []
        for _ in range(steps):
            out.append(TABLE["policy"](1) + forward(1) + self.callback(0))
        return out
"""
MARKERS = {
    ("engine.py", "load"): "weights",
    ("engine.py", "capture"): "graphs",
    ("engine.py", "Sched.init_worker"): "post_capture",
    ("engine.py", "Sched.loop"): "serve",
}
BASE = """\
LIMIT = 4


class A:
    @property
    def x(self):
        return self._x

    @x.setter
    def x(self, v):
        self._x = v

    def f(self, y):
        def inner(z):
            return z + 1

        return inner(y)

    @staticmethod
    def g(y=1):
        return y

    @lru_cache
    def cached(self):
        return 1


def h(n):
    return [i for i in range(n)]
"""


def _edit(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)


class _Engine:
    """The toy engine in a directory of its own, optionally under a recorder."""

    count = 0

    def __init__(self, record=True, markers=MARKERS):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "engine.py")
        with open(self.path, "w") as f:
            f.write(ENGINE)
        _Engine.count += 1
        name = f"_live_update_toy_{_Engine.count}"
        spec = importlib.util.spec_from_file_location(name, self.path)
        self.module = importlib.util.module_from_spec(spec)
        self.recorder = None
        if record:
            self.recorder = StageRecorder(
                self.dir.name,
                markers=markers,
                worker_marker=("engine.py", "Sched.init_worker"),
                forward_marker=("engine.py", "forward"),
                exclude=(),
            )
            self.recorder.start()
        try:
            spec.loader.exec_module(self.module)
            self.sched = self.module.Sched()
            self.sched.init_worker()
            self.sched.init_rest()
            self.out = self.sched.loop(2)
        finally:
            if self.recorder is not None:
                self.recorder.stop()

    def stages(self, qualname):
        return set(self.recorder.functions.get(f"engine.py::{qualname}", {}))

    def close(self):
        self.dir.cleanup()


class TestDiffer(unittest.TestCase):
    def diff(self, old, new):
        d = differ.diff_source(BASE, _edit(BASE, old, new))
        return d.changed, d.refused

    def test_comments_and_moves_change_nothing(self):
        self.assertEqual(self.diff("def h(n):", "# a note\n\n\ndef h(n):"), ([], []))

    def test_body_edits_name_the_outermost_function(self):
        self.assertEqual(self.diff("range(n)", "range(n + 1)"), (["h"], []))
        self.assertEqual(self.diff("return z + 1", "return z + 2"), (["A.f"], []))

    def test_structure_is_refused(self):
        for old, new, reason in [
            ("def g(y=1)", "def g(y=2)", "A.g: signature changed"),
            ("@staticmethod", "@classmethod", "A.g: decorators changed"),
            (
                "LIMIT = 4",
                "LIMIT = 8",
                "<module>: statements outside def/class changed",
            ),
            ("class A:", "class A(dict):", "A: bases changed"),
        ]:
            self.assertEqual(self.diff(old, new), ([], [reason]))
        changed, refused = self.diff("def h(n)", "def h2(n)")
        self.assertEqual((changed, len(refused)), ([], 2))

    def test_same_named_definitions_are_refused(self):
        changed, refused = self.diff("return self._x", "return self._x + 1")
        self.assertEqual(changed, [])
        self.assertIn("definitions with this name changed", refused[0])

    def test_a_refusal_names_the_functions_it_covers(self):
        # Their stage records still decide how heavy the restart is.
        def covered(old, new):
            d = differ.diff_source(BASE, _edit(BASE, old, new))
            return d.refused, d.refused_functions

        self.assertEqual(
            covered("def h(n):\n    return [i for i in range(n)]\n", ""),
            (["h: removed"], ["h"]),
        )
        refused, functions = covered("def h(n)", "def h2(n)")
        self.assertEqual(functions, ["h"])
        self.assertEqual(
            covered("    @staticmethod\n", "    @staticmethod\n    @cache\n"),
            (["A.g: decorators changed"], ["A.g"]),
        )
        everything = ["A", "A.x", "A.f", "A.g", "A.cached"]
        self.assertEqual(
            covered("class A:", "class A(dict):"), (["A: bases changed"], everything)
        )
        self.assertEqual(
            covered("class A:\n", "class A:\n    SIZE = 2\n"),
            (["A: statements outside def/class changed"], everything),
        )
        # Module state can be read from anywhere: no record can bound it.
        self.assertEqual(covered("LIMIT = 4", "LIMIT = 8")[1], [])

    def test_a_nested_signature_is_part_of_the_signature(self):
        # A closure made before the swap keeps its defaults, annotations and
        # decorators, so the swap cannot change them.
        refused = self.diff("def inner(z):", "def inner(z, w=0):")[1]
        self.assertEqual(
            refused,
            [
                "A.f: the definition of A.f.<locals>.inner changed, and what was "
                "made from it before the swap would keep the old one"
            ],
        )
        lam = "def k():\n    return lambda v=1: v\n"
        d = differ.diff_source(lam, lam.replace("v=1", "v=2"))
        self.assertEqual((d.changed, d.refused_functions), ([], ["k"]))
        # A nested function added, or a nested body edited, is a body edit.
        self.assertEqual(
            self.diff(
                "        return inner(y)",
                "        def extra():\n            return 0\n\n"
                "        return inner(y) + extra()",
            ),
            (["A.f"], []),
        )
        self.assertEqual(self.diff("return z + 1", "return z + 2"), (["A.f"], []))

    def test_decorators(self):
        self.assertEqual(self.diff("return y", "return y + 1"), (["A.g"], []))
        self.assertEqual(
            self.diff("return 1", "return 2"),
            ([], ["A.cached: under the decorator lru_cache"]),
        )


class TestLevels(unittest.TestCase):
    def test_level_of(self):
        for stages, level in [
            ([], plan.SWAP),
            (["serve"], plan.RUNTIME),
            (["serve", "fwd"], plan.FORWARD),
            (["graphs"], plan.FORWARD),
            (["backends", "serve"], plan.FORWARD),
            (["graphs", "sched_init"], plan.RESTART),
            (["construct"], plan.RESTART),
            (["weights", "graphs", "serve", "fwd"], plan.WEIGHT),
        ]:
            self.assertEqual(plan.level_of(stages), level, stages)


@unittest.skipUnless(hasattr(sys, "monitoring"), "needs Python 3.12")
class TestRecorderAndPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = _Engine()
        cls.record = cls.engine.recorder.dump()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def plan(self, old, new, records=None):
        records = [self.record] if records is None else records
        return plan.plan([("engine.py", ENGINE, _edit(ENGINE, old, new))], records)

    def test_a_stage_is_the_extent_of_its_marker(self):
        e = self.engine
        self.assertEqual(e.recorder.kind, "rank")
        self.assertEqual(e.stages("load"), {"weights"})
        self.assertEqual(e.stages("capture"), {"graphs"})
        self.assertEqual(e.stages("after_capture"), {"post_capture"})
        self.assertEqual(e.stages("Sched.init_rest"), {"sched_init"})
        self.assertEqual(e.stages("unused"), set())

    def test_a_shared_function_has_every_stage_it_ran_in(self):
        e = self.engine
        self.assertEqual(e.stages("helper"), {"weights", "graphs", "fwd"})
        self.assertEqual(e.stages("layer"), {"graphs", "fwd"})
        self.assertEqual(e.stages("policy"), {"serve"})
        # First seen outside the forward call, then re-armed at its entry.
        self.assertEqual(e.stages("shared"), {"serve", "fwd"})

    def test_the_chain_runs_from_the_marker_to_the_function(self):
        chains = self.engine.recorder.functions["engine.py::helper"]
        self.assertEqual(chains["weights"], ["load", "helper"])
        self.assertEqual(chains["graphs"], ["capture", "layer", "helper"])
        self.assertEqual(chains["fwd"], ["forward", "layer", "helper"])

    def test_levels(self):
        for old, new, level in [
            ("return shared(x)", "return shared(x) + 1", plan.RUNTIME),
            ("return x * 2", "return x * 3", plan.FORWARD),
            ("return layer(1)", "return layer(2)", plan.FORWARD),
            ("return x + 1\n", "return x + 2\n", plan.WEIGHT),
            (
                "after_capture():\n    return 0",
                "after_capture():\n    return 1",
                plan.RESTART,
            ),
            ('TABLE["policy"] = policy', 'TABLE["policy"] = shared', plan.RESTART),
            ("unused():\n    return 0", "unused():\n    return 1", plan.SWAP),
            ("TABLE = {}", "TABLE = dict()", plan.RESTART),
        ]:
            self.assertEqual(self.plan(old, new)["level"], level, old)

    def test_nested_code_is_looked_up_with_its_function(self):
        result = self.plan("(lambda v: v)(0)", "(lambda v: v + 1)(0)")
        self.assertEqual(result["functions"][0]["function"], "engine.py::layer")
        self.assertEqual(result["level"], plan.FORWARD)
        # The differ names the enclosing method, which ran during init. The
        # closure it made ran while serving, and both are on its record.
        result = self.plan("return x + 10", "return x + 11")
        self.assertEqual(set(result["functions"][0]["stages"]), {"sched_init", "serve"})
        self.assertEqual(result["level"], plan.RESTART)

    def test_the_heaviest_level_wins_and_names_the_stages_to_rerun(self):
        new = _edit(
            _edit(ENGINE, "return x * 2", "return x * 3"),
            "return x + 1\n",
            "return x\n",
        )
        result = plan.plan([("engine.py", ENGINE, new)], [self.record])
        self.assertEqual(result["level"], plan.WEIGHT)
        result = self.plan("return x * 2", "return x * 3")
        self.assertEqual(result["rerun"], ["graphs"])

    def test_a_refused_function_keeps_its_record(self):
        # Not swappable, so a warm restart at least. It ran in the weight
        # load, so the weights reload too.
        result = self.plan("def helper(x):", "def helper(x, y=0):")
        self.assertEqual(result["refused"], ["engine.py: helper: signature changed"])
        self.assertEqual(result["level"], plan.WEIGHT)
        result = self.plan("def policy(x):", "def policy(x, y=0):")
        self.assertEqual(result["level"], plan.RESTART)

    def test_a_rank_opens_every_stage_of_the_table(self):
        self.assertEqual(
            self.record["opened"], ["post_capture", "weights", "graphs", "serve"]
        )
        self.assertEqual(self.record["missing"], [])
        self.assertEqual(self.plan("return shared(x)", "return 1")["stale"], [])

    def test_a_stale_table_fails_closed(self):
        # The engine renamed a marker and the table did not follow: the stage
        # never opens, and what ran in it is filed under the enclosing stage.
        def renamed(stage, name):
            markers = {k: v for k, v in MARKERS.items() if v != stage}
            markers[("engine.py", name)] = stage
            engine = _Engine(markers=markers)
            self.addCleanup(engine.close)
            return engine

        engine = renamed("graphs", "capture_all")
        record = engine.recorder.dump()
        self.assertEqual(record["missing"], ["graphs"])
        self.assertEqual(engine.stages("capture"), {"post_capture"})
        # A Runtime edit with a table that matches; now a warm restart.
        result = self.plan("return shared(x)", "return shared(x) + 1", [record])
        self.assertEqual(result["level"], plan.RESTART)
        self.assertEqual(result["stale"], [f"pid {record['pid']}: graphs never opened"])
        # Without the weights stage, any stage may hold weight-loading code.
        record = renamed("weights", "load_all").recorder.dump()
        result = self.plan("return shared(x)", "return shared(x) + 1", [record])
        self.assertEqual(result["level"], plan.WEIGHT)
        # The rank marker itself: no process becomes a rank.
        other = dict(self.record, kind="other")
        result = self.plan("return shared(x)", "return shared(x) + 1", [other])
        self.assertEqual(
            result["stale"], ["no record is from a rank: init_model_worker never ran"]
        )

    def test_removed_and_redecorated_functions_keep_their_records(self):
        # `load` ran while the weights loaded. Removing it, or wrapping it in a
        # decorator, changes what the weights are: the weights reload.
        removed = _edit(
            _edit(ENGINE, "def load():\n    return helper(1)\n\n\n", ""),
            "        load()\n",
            "",
        )
        result = plan.plan([("engine.py", ENGINE, removed)], [self.record])
        self.assertEqual(result["level"], plan.WEIGHT)
        result = self.plan("def load():", "@functools.cache\ndef load():")
        self.assertEqual(result["level"], plan.WEIGHT)
        # A refused class covers every method in it.
        result = self.plan("class Sched:", "class Sched(object):")
        covered = {f["function"] for f in result["functions"]}
        self.assertIn("engine.py::Sched.loop", covered)
        self.assertEqual(result["level"], plan.RESTART)

    def test_other_processes_and_partial_records(self):
        other = dict(self.record, kind="other")
        result = self.plan(
            "return shared(x)", "return shared(x) + 1", [self.record, other]
        )
        self.assertEqual(result["level"], plan.FULL)
        partial = dict(self.record, complete=False)
        result = self.plan(
            "unused():\n    return 0", "unused():\n    return 1", [partial]
        )
        self.assertEqual((result["level"], len(result["unknown"])), (plan.RESTART, 1))


class TestSwap(unittest.TestCase):
    def setUp(self):
        self.engine = _Engine(record=False)
        self.addCleanup(self.engine.close)

    def test_callers_run_the_new_body_without_being_found(self):
        e = self.engine
        self.assertEqual(e.sched.loop(1), [2 + 4 + 10])
        # `policy` is held by a table, `callback` is a closure made at init.
        new = _edit(
            _edit(ENGINE, "return shared(x)", "return 100"),
            "return x + 10",
            "return x + 20",
        )
        report = swap.apply(e.module, ENGINE, new)
        self.assertEqual(report.changed, ["policy", "Sched.make_callback"])
        self.assertEqual(e.sched.loop(1), [100 + 4 + 20])
        swap.rollback(report)
        self.assertEqual(e.sched.loop(1), [2 + 4 + 10])

    def test_refusals(self):
        e = self.engine
        with self.assertRaises(swap.Refused):
            swap.apply(
                e.module, ENGINE, _edit(ENGINE, "def helper(x):", "def helper(x, y=0):")
            )
        stale = _edit(ENGINE, "TABLE = {}", "TABLE = {}\n\n# the tree moved on")
        with self.assertRaises(swap.Refused):
            swap.apply(e.module, stale, _edit(stale, "return shared(x)", "return 100"))
        self.assertEqual(e.sched.loop(1), [2 + 4 + 10])


if __name__ == "__main__":
    unittest.main()
