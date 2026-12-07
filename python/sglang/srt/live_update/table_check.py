# SPDX-License-Identifier: Apache-2.0
"""CI stage-table verifier interface (Part 1.5).

Verifies on CPU, without importing SGLang or PyTorch, that ``STAGE_MARKERS``
in ``recorder.py`` still matches SGLang's scheduler and model-loader sources:
  1. Every marker names an existing function.
  2. ``Scheduler.init_model_worker`` invokes scheduler stage markers in order.
  3. The ``SERVE`` marker names the function the event-loop supervisor re-enters.
  4. Live stages and post-capture steps match ``REVIEWED_STEPS``.
  5. Every ``BaseModelLoader`` subclass opens ``Stage.WEIGHTS``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from sglang.srt.live_update.recorder import STAGE_MARKERS

# Reviewed statement-level callees for live stages and post-capture startup,
# keyed by ``(package_relative_path, qualname)``. Filled in Part 1.5.
REVIEWED_STEPS: dict[tuple[str, str], tuple[str, ...]] = {}


@dataclass(frozen=True, kw_only=True)
class StageTableProblem:
    """One mismatch found between ``STAGE_MARKERS`` / ``REVIEWED_STEPS`` and source."""

    category: str
    location: str
    message: str


def package_root() -> str:
    """Return the ``sglang`` package directory anchoring ``STAGE_MARKERS`` paths."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def check_stage_table(root: Optional[str] = None) -> list[StageTableProblem]:
    """Verify ``STAGE_MARKERS`` and ``REVIEWED_STEPS`` against source under ``root``."""
    _ = (root, STAGE_MARKERS)
    raise NotImplementedError(
        "the stage-table CI check lands with sgl-project/sglang#55337 Part 1.5"
    )


def source_files(root: Optional[str] = None) -> list[str]:
    """Package-relative paths read by ``check_stage_table``."""
    _ = root
    raise NotImplementedError(
        "the stage-table CI check lands with sgl-project/sglang#55337 Part 1.5"
    )
