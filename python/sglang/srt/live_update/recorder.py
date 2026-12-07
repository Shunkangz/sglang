# SPDX-License-Identifier: Apache-2.0
"""Stage recorder interface: which startup stages each function ran in (Part 1.3).

A stage is open while its marker function runs. Every Python code object that
starts while a stage is open is recorded under that stage via Python 3.12's
``sys.monitoring`` without building a static call graph.

Standard library + ``schema`` only so process bootstrap (``sglang/__init__.py``
or a ``sitecustomize`` shim) can arm the recorder before the rest of SGLang is
imported.
"""

from __future__ import annotations

import contextlib
import sys
from abc import ABC, abstractmethod
from typing import Iterator, Optional, Sequence

from sglang.srt.live_update.schema import STAGES, Stage, StageRecord

SCHED = "srt/managers/scheduler.py"
LOADER = "srt/model_loader/loader.py"
RUNNER = "srt/model_executor/model_runner.py"
EXPERT_PACK_LOADER = "srt/model_loader/expert_pack_loader.py"
IPC_LOADER = "srt/weight_cache/ipc_loader.py"

# Marker function -> stage open while it runs. ``*`` matches any class in file.
# Checked against SGLang source by ``table_check.py`` (Part 1.5).
STAGE_MARKERS: dict[tuple[str, str], Stage] = {
    (SCHED, "Scheduler.init_tp_model_worker"): Stage.LOAD_OTHER,
    (LOADER, "_initialize_model"): Stage.CONSTRUCT,
    (LOADER, "*.load_model"): Stage.WEIGHTS,
    (EXPERT_PACK_LOADER, "ExpertPackModelLoader.load_model"): Stage.WEIGHTS,
    (IPC_LOADER, "WeightCacheModelLoader.load_model"): Stage.WEIGHTS,
    (LOADER, "*.load_weights_and_postprocess"): Stage.WEIGHTS,
    (SCHED, "Scheduler.init_memory_pools"): Stage.POOLS,
    (SCHED, "Scheduler.init_all_attention_backends"): Stage.BACKENDS,
    (SCHED, "Scheduler.init_all_cuda_graphs"): Stage.GRAPHS,
    (SCHED, "Scheduler.init_model_worker"): Stage.POST_CAPTURE,
    (SCHED, "_dispatch_event_loop_once"): Stage.SERVE,
}

# Outside every marker the stage is ``BOOT`` until this returns, then
# ``SCHED_INIT``. A process running it is classified as ``ProcessKind.RANK``.
WORKER_MARKER: tuple[str, str] = (SCHED, "Scheduler.init_model_worker")

# While this runs on a thread of a serving rank, calls on that thread tag ``FWD``.
FORWARD_MARKER: tuple[str, str] = (RUNNER, "ModelRunner.forward")

# Process-wide slot on ``sys`` so a pre-import shim and later package imports
# share the same recorder instance.
_RECORDER_SLOT = "_sglang_live_update_recorder"

__all__ = [
    "EXPERT_PACK_LOADER",
    "FORWARD_MARKER",
    "IPC_LOADER",
    "LOADER",
    "RUNNER",
    "SCHED",
    "STAGES",
    "STAGE_MARKERS",
    "StageRecorder",
    "WORKER_MARKER",
    "arm",
    "armed",
    "is_armed",
    "load_records",
]


class StageRecorder(ABC):
    """Per-process recorder mapping ``<file>::<qualname>`` to startup stages."""

    @abstractmethod
    def start(self) -> None:
        """Install ``sys.monitoring`` callbacks (requires Python 3.12+)."""

    @abstractmethod
    def stop(self) -> None:
        """Disable monitoring callbacks and release the ``sys.monitoring`` tool id."""

    @abstractmethod
    @contextlib.contextmanager
    def stage(self, stage: Stage) -> Iterator[None]:
        """Explicitly open ``stage`` on the current thread/task until exit.

        Used by non-scheduler processes such as the weight-cache daemon
        (``with recorder.stage(Stage.WEIGHTS): ...``) and explicit stage
        re-runs during commit.
        """
        yield  # pragma: no cover

    @abstractmethod
    def snapshot(self) -> StageRecord:
        """Return an immutable point-in-time ``StageRecord`` of this process."""

    @abstractmethod
    def functions_in_stage(self, *stages: Stage) -> tuple[str, ...]:
        """Sorted ``<file>::<qualname>`` keys recorded in any of ``stages``.

        Consumed by weight-code digesting (Part 2.3) and forward-code digesting
        for saved CUDA graphs (Part 2.4).
        """

    @abstractmethod
    def missing_stages(self) -> tuple[Stage, ...]:
        """Expected rank stages that never opened; non-empty fails closed."""

    @abstractmethod
    def record_swapped_function(self, old_key: str, new_key: str) -> None:
        """Carry forward stage membership from ``old_key`` to a swapped function."""

    @abstractmethod
    def flush(self) -> None:
        """Atomically persist the latest record to disk if an output dir is set."""


def arm(out_dir: Optional[str] = None, *, flush_s: float = 2.0) -> StageRecorder:
    """Start the process-wide stage recorder and attach it to ``sys``."""
    raise NotImplementedError(
        "the stage recorder lands with sgl-project/sglang#55337 Part 1.3"
    )


def armed() -> Optional[StageRecorder]:
    """Return the process-wide armed recorder, or ``None`` if recording is off."""
    return getattr(sys, _RECORDER_SLOT, None)


def is_armed() -> bool:
    """True when the stage recorder is active in this process."""
    return armed() is not None


def load_records(paths: Sequence[str]) -> list[StageRecord]:
    """Load persisted ``record-*.json`` files from file or directory paths."""
    raise NotImplementedError(
        "loading stage records lands with sgl-project/sglang#55337 Part 1.3"
    )
