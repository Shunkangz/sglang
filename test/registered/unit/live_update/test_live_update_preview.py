# SPDX-License-Identifier: Apache-2.0
"""A planning preview must match the patched files and leave the live tree intact."""

import os
from pathlib import Path

import pytest

from sglang.srt.live_update.source_tree import (
    InvalidSourcePathError,
    SourceTree,
    StaleTreeError,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _digests(tree):
    return tree.digest(), tree.weight_digest(), tree.forward_digest()


def test_preview_matches_fresh_tree_and_is_candidate_local(tmp_path):
    tree = SourceTree(str(tmp_path / "live"))
    tree.write_bytes(
        {
            "a.py": b"def first(): return 1\n",
            "b.py": b"def other(): return 2\n",
            "call.py": b"from sglang.a import first\n",
            "srt/models/layer.py": b"def compute(): return 1\r\n",
            "kernels/run.py": b'HEADER = "outer.cuh"\n',
            "kernels/outer.cuh": b'#include "initial.h"\n',
            "kernels/blob.co": b"\x00\xff",
        }
    )
    base = _digests(tree)
    original = tree.read_all_bytes()
    for module, name in (("a", "first"), ("b", "other"), ("a", "first")):
        patch = {
            "call.py": f"from sglang.{module} import {name}\n".encode(),
            "srt/models/layer.py": b"def compute(): return 7\r\n",
            "kernels/outer.cuh": f'#include "{module}.h"\n'.encode(),
            "kernels/blob.co": b"",
        }
        disk = SourceTree(str(tmp_path / "reference"))
        disk.write_bytes(original | patch)
        stage = tree.stage_for_plan(patch, base_digest=base[0])
        try:
            assert stage.read_all_bytes() == original | patch
            assert tree.read_all_bytes() == original
            assert _digests(stage) == _digests(disk)
            assert stage.weight_digest() != base[1]
            assert stage.forward_digest() != base[2]
            stage.verify_staged()
        finally:
            stage.discard_staged()
        assert not Path(stage.root).exists()
        assert _digests(tree) == base


def test_preview_reuses_only_verified_files(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({"unchanged.py": "x = 1", "a.py": "x = 2"})
    base = tree.digest()
    for v in (3, 4):
        stage = tree.stage_for_plan({"a.py": f"x = {v}".encode()}, base_digest=base)
        try:
            stage.verify_staged()
            assert stage.read("unchanged.py") == "x = 1"
            assert tree.read("a.py") == "x = 2"
        finally:
            stage.discard_staged()

    # Refresh after hardlink cleanup, then change only the contents and ctime.
    assert tree.digest() == base
    unchanged = tmp_path / "unchanged.py"
    stat = unchanged.stat()
    unchanged.write_text("x = 9")
    os.utime(unchanged, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(StaleTreeError):
        tree.stage_for_plan({"a.py": b"x = 3"}, base_digest=base)


@pytest.mark.parametrize("path", ["b.py", "kernels/b.h"])
def test_preview_rejects_drift_during_planning(tmp_path, path):
    tree = SourceTree(str(tmp_path))
    tree.write({"a.py": "x = 2", path: "x = 1"})
    base = tree.digest()
    warm = tree.stage_for_plan({}, base_digest=base)
    try:
        warm.verify_staged()
    finally:
        warm.discard_staged()
    stage = tree.stage_for_plan({"a.py": b"x = 3"}, base_digest=base)
    try:
        (Path(stage.root) / path).write_text("x = 4")
        stage.digest()  # Refreshing the signature cache must not mask drift.
        with pytest.raises(StaleTreeError, match=path):
            stage.verify_staged()
    finally:
        stage.discard_staged()


def test_preview_path_guards_and_structural_changes(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({"a.py": "x = 1"})
    base = tree.digest()
    for patch in ({"a.py": None}, {"nested/b.py": b"x = 3"}):
        stage = tree.stage_for_plan(patch, base_digest=base)
        try:
            assert isinstance(stage, SourceTree)
            assert stage.digest() != base
        finally:
            stage.discard_staged()
    (tmp_path / "link.py").symlink_to("a.py")
    for path in ("link.py", "../a.py", "a.py"):
        with pytest.raises(InvalidSourcePathError):
            tree.stage_for_plan({path: b"x = 3"}, base_digest=base)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
