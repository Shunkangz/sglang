# SPDX-License-Identifier: Apache-2.0
"""In-place Python code-object swapper interface (Part 3.1).

Replaces ``function.__code__`` in place while preserving module, class, and
function object identity so bound methods cached in dispatch tables, closures,
custom-op registrations, and ``isinstance`` checks remain valid. Modules are
never re-imported.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Sequence

from sglang.srt.live_update.schema import FileChange, SwapReport

if TYPE_CHECKING:
    from sglang.srt.live_update.source_tree import SourceTree


class CodeSwapper(ABC):
    """Replace loaded Python function code objects in place with undo support."""

    @abstractmethod
    def apply(self, path: str, old_src: str, new_src: str) -> SwapReport:
        """Swap changed function bodies in the loaded module for ``path``.

        Refuses frames that never return (except the supervised scheduler loop),
        closure freevar mismatches, and non-one-to-one code object matches by
        raising ``EditRefusedError``.
        """

    @abstractmethod
    def rollback(self, report: SwapReport) -> None:
        """Restore previous ``__code__`` objects captured in ``report.undo_token``."""

    def apply_batch(self, changes: Sequence[FileChange]) -> list[SwapReport]:
        """Atomically swap every Python file in ``changes``.

        If any file fails, every previously swapped file is rolled back in
        reverse order before re-raising.
        """
        applied: list[SwapReport] = []
        try:
            for change in changes:
                if not change.is_python:
                    continue
                if change.old_content is None or change.new_content is None:
                    continue
                report = self.apply(
                    change.path,
                    change.old_content.decode("utf-8"),
                    change.new_content.decode("utf-8"),
                )
                applied.append(report)
        except BaseException:
            self.rollback_batch(applied)
            raise
        return applied

    def rollback_batch(self, reports: Sequence[SwapReport]) -> None:
        """Roll back ``reports`` in reverse application order."""
        for report in reversed(reports):
            self.rollback(report)

    @abstractmethod
    def verify_loaded_code(
        self, source_tree: SourceTree, changed_keys: Sequence[str]
    ) -> list[str]:
        """Compare live loaded functions against code compiled from ``source_tree``.

        Ignores line numbers. Returns mismatch descriptions (empty list = pass).
        """


def apply(path: str, old_src: str, new_src: str) -> SwapReport:
    """Replace ``__code__`` objects for changed functions in ``path``."""
    _ = (path, old_src, new_src)
    raise NotImplementedError("code swap lands with sgl-project/sglang#55337 Part 3.1")


def rollback(report: SwapReport) -> None:
    """Restore ``__code__`` objects undone from ``report``."""
    _ = report
    raise NotImplementedError(
        "code swap rollback lands with sgl-project/sglang#55337 Part 3.1"
    )
