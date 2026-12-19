# SPDX-License-Identifier: Apache-2.0
"""Exercise real CPython monitoring with small, CPU-only resource builders."""

import ast
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from sglang.srt.live_update import recorder
from sglang.srt.live_update.differ import diff_source
from sglang.srt.live_update.plan import FileChange, Level, plan
from sglang.srt.live_update.recorder import (
    LIVE_ENTRIES,
    ProcessRole,
    Stage,
    StageRecord,
    record_stage,
)
from sglang.srt.live_update.source_tree import SourceTree
from sglang.srt.live_update.stage_checks import _collect_qualnames, check_stage_markers
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def state(tmp_path, monkeypatch):
    if not hasattr(sys, "monitoring"):
        pytest.skip("Scoped recording requires Python 3.12+")
    state = recorder._RecorderState("", str(tmp_path))
    monkeypatch.setattr(recorder, "_STATE", state)
    recorder.bind_process(ProcessRole.WEIGHT_DAEMON, rank=2)
    yield state
    assert state.tool_id is None
    assert not state.active


def _functions(tmp_path):
    namespace = {"record_stage": record_stage, "Stage": Stage}
    source = """
def helper(x): return x + 1
def unrelated(): pass
@record_stage(Stage.GRAPHS)
def capture(x): return helper(x)
@record_stage(Stage.WEIGHTS)
def load(x):
    return capture(x)
"""
    exec(compile(source, str(tmp_path / "model.py"), "exec"), namespace)
    return namespace


def test_nested_builders_and_later_capture(state, tmp_path):
    f = _functions(tmp_path)
    assert not recorder.finish_warmup()
    assert f["load"].__name__ == "load"
    assert f["load"](4) == 5
    assert recorder.finish_warmup()
    assert state.tool_id is None
    f["unrelated"]()
    with recorder.capture_scope(Stage.BACKENDS):
        assert not recorder.snapshot().coverage_complete
        f["helper"](0)
    snapshot = recorder.snapshot()
    assert snapshot.coverage_complete and not snapshot.monitoring_gap
    assert set(snapshot.functions["model.py::helper"]) == {
        Stage.GRAPHS,
        Stage.WEIGHTS,
        Stage.BACKENDS,
    }
    assert set(snapshot.functions["model.py::load"]) == {Stage.WEIGHTS}
    assert "model.py::unrelated" not in snapshot.functions
    assert state.tool_id is None


def test_existing_pool_and_overlapping_builds(state, tmp_path):
    f = _functions(tmp_path)
    with ThreadPoolExecutor(1) as pool:
        pool.submit(f["unrelated"]).result()
        with recorder.capture_scope(Stage.WEIGHTS):
            assert pool.submit(f["capture"], 1).result() == 2
            assert state.tool_id is not None
            assert set(recorder.snapshot().functions["model.py::helper"]) == {
                Stage.WEIGHTS,
                Stage.GRAPHS,
            }
        assert state.tool_id is None
        pool.submit(f["unrelated"]).result()
    snapshot = recorder.snapshot()
    assert set(snapshot.functions["model.py::helper"]) == {Stage.WEIGHTS, Stage.GRAPHS}
    assert "model.py::unrelated" not in snapshot.functions


def test_failure_releases_events_and_latches_gap(state, tmp_path):
    f = _functions(tmp_path)
    with pytest.raises(TypeError):
        f["load"](None)
    assert state.tool_id is None
    assert not recorder.finish_warmup()
    assert recorder.snapshot().monitoring_gap
    f["load"](0)
    assert recorder.snapshot().monitoring_gap
    assert plan([], [recorder.snapshot()]).reload_weights


def test_disabled_decorator_does_not_enable_monitoring(monkeypatch, tmp_path):
    monkeypatch.setattr(recorder, "_STATE", None)
    f = _functions(tmp_path)
    assert f["load"](3) == 4
    assert recorder.snapshot() is None
    with pytest.raises(TypeError):

        @record_stage(Stage.WEIGHTS)
        def deferred():
            yield 1


def test_missing_decorator_detected(tmp_path):
    (tmp_path / "m.py").write_text("@record_stage(Stage.WEIGHTS)\ndef build(): pass\n")
    errors = check_stage_markers(tmp_path, {("m.py", "build"): Stage.GRAPHS}, ())
    assert any("@record_stage(Stage.GRAPHS)" in error for error in errors)


@pytest.mark.parametrize("entry,stage", LIVE_ENTRIES.items())
def test_real_serving_contracts_without_tracing(tmp_path, entry, stage):
    path, qual = entry
    source = (Path(recorder.__file__).parents[2] / path).read_text()
    fn = _collect_qualnames(ast.parse(source))[qual]
    lines = source.splitlines(keepends=True)
    lines.insert(fn.end_lineno, " " * (fn.col_offset + 4) + "pass\n")
    new = "".join(lines)
    assert diff_source(source, new).changed == (qual,)
    change = FileChange(path=path, old=source, new=new)
    rank = StageRecord(
        pid=1, role=ProcessRole.RANK, coverage_complete=True, loaded_files=(path,)
    )
    tree = SourceTree(str(tmp_path))
    parent = StageRecord(
        pid=3, role=ProcessRole.HTTP, coverage_complete=True, loaded_files=(path,)
    )
    result = plan(
        [change], [rank, parent], tree, backend_certified=True, allow_live_runtime=True
    )
    if stage == Stage.SERVE:
        assert result.level == Level.RUNTIME and result.reenter_event_loop
    else:
        assert result.level == Level.MODEL_FORWARD and result.rerun == (Stage.GRAPHS,)
    assert plan([change], [rank], tree).level == Level.WARM_RESTART

    registered = StageRecord(
        pid=3,
        role=ProcessRole.HTTP,
        coverage_complete=True,
        registered=(f"{path}::{qual}",),
    )
    assert plan([change], [rank, registered], tree).level == Level.FULL_RESTART

    # The static contract never overrides a second consumer's resource.
    other = StageRecord(
        pid=2,
        role=ProcessRole.RANK,
        rank=1,
        coverage_complete=True,
        functions={f"{path}::{qual}": {Stage.WEIGHTS: ()}},
    )
    result = plan(
        [change], [rank, other], tree, backend_certified=True, allow_live_runtime=True
    )
    assert result.level == Level.WEIGHT and result.reload_weights


def test_unknown_helper_and_missing_producer(tmp_path):
    tree = SourceTree(str(tmp_path))
    change = FileChange(
        path="srt/example.py", old="def f(): return 1", new="def f(): return 2"
    )
    rank = StageRecord(pid=1, role=ProcessRole.RANK, coverage_complete=True)
    assert plan([change], [rank], tree).level == Level.WARM_RESTART
    parent = StageRecord(
        pid=2,
        role=ProcessRole.HTTP,
        coverage_complete=True,
        loaded_files=(change.path,),
    )
    assert plan([change], [rank, parent], tree).level == Level.FULL_RESTART
    result = plan(
        [change], [rank], tree, expected_processes=[(ProcessRole.WEIGHT_DAEMON, 0)]
    )
    assert result.stale and result.reload_weights


def test_escaped_lambda_requires_restart():
    old = "def factory(): return lambda x: x + 1"
    assert diff_source(old, old.replace("+ 1", "+ 2")).refused


def test_triton_hook_only_installed_during_build(state, monkeypatch, tmp_path):
    from types import SimpleNamespace

    class FakeJIT:
        def run(self, value):
            return self.fn(value)

    jit = FakeJIT()
    jit.fn = _functions(tmp_path)["helper"]
    original = FakeJIT.run
    monkeypatch.setitem(
        sys.modules, "triton.runtime.jit", SimpleNamespace(JITFunction=FakeJIT)
    )
    with recorder.capture_scope(Stage.GRAPHS):
        assert FakeJIT.run is not original
        assert jit.run(1) == 2
    assert FakeJIT.run is original
    assert recorder.snapshot().loaded_kernels == ("model.py::helper",)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
