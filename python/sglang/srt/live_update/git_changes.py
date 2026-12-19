# SPDX-License-Identifier: Apache-2.0
"""Preview edits from a Git checkout against the engine's local package copy.

    python -m sglang.srt.live_update.git_changes /path/to/active/sglang

Git enumerates worktree paths. SourceTree's copy rules include untracked and
even Git-ignored files unless SourceTree excludes them. Rerun against the
current active directory after each update, including after a checkout revert.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from sglang.srt.live_update.source_tree import (
    InvalidSourcePathError,
    SourceTree,
    StaleTreeError,
    validate_rel_path,
)


def discover_changes(
    active: SourceTree, checkout: str | Path = "."
) -> tuple[str, dict[str, bytes | None]]:
    """Return (base_digest, files) for active.stage_bytes(files, base_digest)."""
    root = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=checkout, text=True
    ).rstrip("\n")
    base_digest, remaining = active.manifest()
    package = Path(root) / "python/sglang"
    # Do not use HEAD or the index as the content baseline. Include ignored
    # worktree files too, since the engine copies them unless excluded below.
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--", "."],
        cwd=package,
    )
    files: dict[str, bytes | None] = {}
    for raw in sorted(set(paths.split(b"\0"))):
        if not raw:
            continue
        try:
            path = validate_rel_path(os.fsdecode(raw))
        except InvalidSourcePathError:
            continue
        file = package / path
        if file.is_file() and file.resolve().is_relative_to(package):
            data = file.read_bytes()
            if remaining.pop(path, None) != hashlib.sha256(data).digest():
                files[path] = data

    files.update(dict.fromkeys(remaining))
    if active.digest() != base_digest:
        raise StaleTreeError("Active tree changed during discovery")
    return base_digest, files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("active", help="isolated active sglang package directory")
    parser.add_argument("--checkout", default=".", help="directory in the Git checkout")
    args = parser.parse_args()
    digest, files = discover_changes(SourceTree(args.active), args.checkout)
    print(
        json.dumps(
            {
                "base_digest": digest,
                "changed": [p for p, data in files.items() if data is not None],
                "deleted": [p for p, data in files.items() if data is None],
            }
        )
    )


if __name__ == "__main__":
    main()
