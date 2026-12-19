# SPDX-License-Identifier: Apache-2.0
"""Checkout discovery follows the active tree across successive updates."""

import json
import subprocess
import sys

import pytest

from sglang.srt.live_update.git_changes import discover_changes, main
from sglang.srt.live_update.source_tree import SourceTree, StaleTreeError
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    for var in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(var, raising=False)
    repo = tmp_path / "repo"
    package = repo / "python/sglang"
    package.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (package / "a.py").write_bytes(b"x = 1\n")
    subprocess.run(["git", "add", "python/sglang/a.py"], cwd=repo, check=True)
    (package / "a.py").write_bytes(b"x = 2\r\n")
    (package / "old.bin").write_bytes(b"\xff")
    return package, SourceTree.copy_from(package, tmp_path / "active")


def test_update_and_revert(checkout):
    package, active = checkout
    index = package.parents[1] / ".git/index"
    original_index = index.read_bytes()
    assert discover_changes(active, package) == (active.digest(), {})

    (package / "a.py").write_bytes(b"x = 3\r\n")
    (package / "old.bin").unlink()
    (package / "new file.bin").write_bytes(b"\x00\xff")
    (package / "empty").touch()
    (package / "ignored.pyc").touch()
    digest, files = discover_changes(active, package)
    assert files == {
        "a.py": b"x = 3\r\n",
        "old.bin": None,
        "new file.bin": b"\x00\xff",
        "empty": b"",
    }
    staged = active.stage_bytes(files, digest)
    try:
        assert discover_changes(staged, package) == (staged.digest(), {})
    finally:
        staged.discard_staged()
    assert discover_changes(active, package) == (digest, files)
    active.write_bytes(files, base_digest=digest)
    assert discover_changes(active, package) == (active.digest(), {})

    assert index.read_bytes() == original_index
    subprocess.run(["git", "restore", "a.py"], cwd=package, check=True)
    (package / "new file.bin").unlink()
    assert discover_changes(active, package) == (
        active.digest(),
        {"a.py": b"x = 1\n", "new file.bin": None},
    )


def test_cli_uses_package_copy_rules(checkout, monkeypatch, capsys):
    package, active = checkout
    (package / "alias.py").symlink_to("a.py")
    (package / "external").symlink_to(__file__)
    (package / "old.bin").unlink()
    monkeypatch.chdir(package)
    monkeypatch.setattr(sys, "argv", ["git_changes", active.root])
    main()
    assert json.loads(capsys.readouterr().out) == {
        "base_digest": active.digest(),
        "changed": ["alias.py"],
        "deleted": ["old.bin"],
    }


def test_active_drift(checkout, monkeypatch):
    package, active = checkout
    snapshot = active.manifest

    def read_and_edit():
        files = snapshot()
        monkeypatch.setattr(active, "manifest", snapshot)
        active.write_bytes({"a.py": b"x = 4"})
        return files

    monkeypatch.setattr(active, "manifest", read_and_edit)
    with pytest.raises(StaleTreeError):
        discover_changes(active, package)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
