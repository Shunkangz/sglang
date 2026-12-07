# SPDX-License-Identifier: Apache-2.0
"""Engine-owned source tree interface (Part 1.2, 2.3, 2.4).

With ``--enable-live-update``, the launcher copies the SGLang source tree (and
FlashInfer headers/sources when supported) into an engine-owned directory and
re-executes from that copy. The engine never imports from the working tree the
developer or agent edits directly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

from sglang.srt.live_update.schema import FileChange


@dataclass(frozen=True, kw_only=True)
class SourceTreeSnapshot:
    """Rollback token produced by ``SourceTree.write_files``.

    ``previous_files`` maps each touched relative path to its bytes before the
    write, or ``None`` if the file did not previously exist.
    """

    tree_digest: str
    previous_files: Mapping[str, Optional[bytes]] = field(default_factory=dict)


class SourceTree(ABC):
    """Engine-owned copy of the source tree, its digests, and atomic updates."""

    @property
    @abstractmethod
    def root(self) -> str:
        """Absolute path to the engine-owned ``sglang`` package directory."""

    @property
    @abstractmethod
    def flashinfer_root(self) -> Optional[str]:
        """Absolute path to the engine-owned FlashInfer C++ copy, if present."""

    @abstractmethod
    def validate_paths(
        self,
        paths: Sequence[str],
        *,
        files: Optional[Mapping[str, bytes]] = None,
        max_total_bytes: Optional[int] = None,
    ) -> None:
        """Validate candidate paths against the trust boundary.

        Raises ``InvalidPathError`` if any path is absolute, traverses outside
        ``root`` / ``flashinfer_root``, crosses a symlink escape, or exceeds
        ``max_total_bytes``.
        """

    @abstractmethod
    def tree_digest(self) -> str:
        """Content digest of the entire active engine-owned source tree."""

    @abstractmethod
    def read_file(self, rel_path: str) -> Optional[bytes]:
        """Read bytes for ``rel_path`` in the engine copy, or ``None`` if absent."""

    @abstractmethod
    def diff_against(
        self,
        files: Mapping[str, bytes],
        deleted_files: Sequence[str] = (),
    ) -> list[FileChange]:
        """Build ``FileChange`` entries comparing candidates against the active tree."""

    @abstractmethod
    def write_files(
        self,
        files: Mapping[str, bytes],
        deleted_files: Sequence[str] = (),
    ) -> SourceTreeSnapshot:
        """Atomically write candidate edits into the engine copy.

        Returns a ``SourceTreeSnapshot`` that ``restore()`` can roll back to.
        """

    @abstractmethod
    def restore(self, snapshot: SourceTreeSnapshot) -> None:
        """Restore the engine copy to ``snapshot``. Must be idempotent."""

    @abstractmethod
    def stage_copy(
        self,
        files: Mapping[str, bytes],
        deleted_files: Sequence[str] = (),
    ) -> str:
        """Create a temporary staging copy with candidate edits applied.

        Used by ``prepare`` so kernel builder subprocesses compile candidate
        sources without mutating the running engine's tree.
        """

    @abstractmethod
    def cleanup_stage_copy(self, staging_root: str) -> None:
        """Remove a staging directory created by ``stage_copy``. Idempotent."""

    @abstractmethod
    def digest_functions(self, function_keys: Sequence[str]) -> str:
        """Deterministic digest over the sources of ``<file>::<qualname>`` keys.

        Used to compute the weight-code digest (Part 2.3) and forward-code
        digest for saved CUDA graph archives (Part 2.4).
        """


def running_from_engine_copy() -> bool:
    """True if this process already executes from the engine-owned tree copy."""
    raise NotImplementedError(
        "engine-owned source tree lands with sgl-project/sglang#55337 Part 1.2"
    )


def reexec_from_engine_copy() -> None:
    """Copy the source tree, set recorder bootstrap env, and re-exec in place."""
    raise NotImplementedError(
        "engine-owned source tree lands with sgl-project/sglang#55337 Part 1.2"
    )
