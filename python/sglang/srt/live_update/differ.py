# SPDX-License-Identifier: Apache-2.0
"""AST source differ interface (Part 1.4).

Compares two versions of a Python file by definition rather than line diff.
Reports outermost qualified names whose function body changed (eligible for
in-place ``__code__`` swap), live-addable top-level definitions, and structural
refusals together with the functions those refusals cover so the planner still
consults their stage records for restart weight.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Sequence

from sglang.srt.live_update.schema import FileChange, FileDiff

# Decorators under which the function's own ``__code__`` object is still what
# runs on each call. Edits under any other decorator (e.g. ``triton.jit``,
# ``torch.compile``) are refused unless a kernel adapter handles them.
TRANSPARENT_DECORATORS: frozenset[str] = frozenset(
    {
        "staticmethod",
        "classmethod",
        "property",
        "abstractmethod",
        "abc.abstractmethod",
        "override",
        "typing.override",
        "final",
        "typing.final",
        "contextmanager",
        "contextlib.contextmanager",
        "wraps",
        "functools.wraps",
        "torch.no_grad",
        "torch.inference_mode",
    }
)


class SourceDiffer(ABC):
    """Diff Python source files by AST definition."""

    @abstractmethod
    def diff_source(
        self,
        old_src: Optional[str],
        new_src: Optional[str],
        *,
        path: str = "",
    ) -> FileDiff:
        """Compare two versions of one Python file; ``None`` means absent."""

    def diff_changes(self, changes: Sequence[FileChange]) -> list[FileDiff]:
        """Diff every Python file in ``changes``; non-Python files are refused here."""
        diffs: list[FileDiff] = []
        for change in changes:
            if change.is_python:
                old_src = (
                    change.old_content.decode("utf-8")
                    if change.old_content is not None
                    else None
                )
                new_src = (
                    change.new_content.decode("utf-8")
                    if change.new_content is not None
                    else None
                )
                diffs.append(self.diff_source(old_src, new_src, path=change.path))
            elif change.old_content != change.new_content:
                diffs.append(
                    FileDiff(
                        path=change.path,
                        refused=(f"{change.path}: non-Python source change",),
                    )
                )
        return diffs


def diff_source(
    old_src: Optional[str], new_src: Optional[str], *, path: str = ""
) -> FileDiff:
    """Compare two versions of one Python file by AST definition."""
    raise NotImplementedError(
        "the AST differ lands with sgl-project/sglang#55337 Part 1.4"
    )
