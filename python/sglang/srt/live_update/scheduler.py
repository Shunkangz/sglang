# SPDX-License-Identifier: Apache-2.0
"""Scheduler and HTTP-process supervisor adapter interfaces (Parts 1.6, 2, 3.2, 5).

Defines the clean boundary between ``sglang.srt.live_update`` and SGLang's
runtime processes:
  * ``RankSchedulerAdapter`` wraps one TP rank's ``Scheduler`` (idle checks,
    drain/retract, GPU stream fence, KV flush, control-plane all-gather,
    event-loop supervisor re-entry, and post-release rank abort).
  * ``HttpSupervisorAdapter`` wraps the HTTP process (``TokenizerManager``,
    ``Engine``, ``SubprocessWatchdog``) for warm rank restarts and readiness/
    health state reporting.
  * ``EventLoopSupervisor`` specifies the Part 5.1 supervisor contract that
    re-enters ``_dispatch_event_loop_once`` after a Runtime swap.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional, Protocol, TypeVar

from sglang.srt.live_update.schema import (
    BusyPolicy,
    LiveUpdateReply,
    LiveUpdateRequest,
)

T = TypeVar("T")


class RankSchedulerAdapter(ABC):
    """Per-rank bridge between ``LiveUpdateManager`` and ``Scheduler``."""

    @property
    @abstractmethod
    def rank_id(self) -> int:
        """This rank's index within the control-request group."""

    @property
    @abstractmethod
    def world_size(self) -> int:
        """Total number of ranks executing a control request in the same step."""

    @abstractmethod
    def is_fully_idle(self) -> bool:
        """True when no requests are running, queued, or pending overlap."""

    @abstractmethod
    def drain_or_retract(self, policy: BusyPolicy, *, deadline_s: float) -> bool:
        """Prepare the scheduler for commit under ``policy``.

        * ``BusyPolicy.REFUSE``: return ``is_fully_idle()`` without waiting.
        * ``BusyPolicy.RETRACT``: retract running requests back to the waiting
          queue until idle or ``deadline_s`` elapses.
        * ``BusyPolicy.KEEP``: leave eligible in-flight requests running.

        Returns ``True`` when the rank is ready to proceed with commit.
        """

    @abstractmethod
    def wait_for_launched_forward(self) -> None:
        """Fence host/schedule work behind all previously launched GPU forwards."""

    @abstractmethod
    def flush_kv_cache(self, *, empty_cache: bool = True) -> bool:
        """Flush KV cache, radix tree, and allocator pools (``Scheduler.flush_cache``)."""

    @abstractmethod
    def request_event_loop_restart(self) -> None:
        """Signal the event-loop supervisor to leave and re-enter the loop (Part 5.1).

        Only valid on an idle engine after swapping Runtime-layer code.
        """

    @abstractmethod
    def all_gather_object(self, obj: T) -> list[T]:
        """Gather ``obj`` across every rank in the control step in rank order.

        Backed by ``control_request_all_gather_object`` so per-rank plans and
        commit ballots fold unanimously without collective deadlock.
        """

    @abstractmethod
    def has_open_control_transaction(self) -> bool:
        """True if another control transaction (weight update, LoRA, etc.) is open."""

    @abstractmethod
    def free_device_memory_bytes(self) -> Optional[int]:
        """Available device memory in bytes for graph recapture headroom checks."""

    @abstractmethod
    def abort_rank(self, reason: str) -> None:
        """Abort this rank after an unrecoverable post-release failure.

        Must trigger the existing SIGQUIT crash path so sibling ranks do not
        hang waiting in a collective and the HTTP supervisor can warm-restart
        the ranks from the restored previous source tree.
        """


class HttpSupervisorAdapter(ABC):
    """HTTP-process bridge to ``TokenizerManager``, ``Engine``, and watchdog (Part 2)."""

    @abstractmethod
    def set_updating(self, updating: bool) -> None:
        """Toggle updating state so ``/ready`` returns 503 and ``/health`` reports updating."""

    @abstractmethod
    def is_updating(self) -> bool:
        """True while a commit or warm restart holds the rank processes."""

    @abstractmethod
    async def dispatch_to_ranks(
        self, request: LiveUpdateRequest
    ) -> list[LiveUpdateReply]:
        """Fan ``request`` out to rank processes and await replies under ``deadline_s``."""

    @abstractmethod
    async def restart_ranks(self, *, deadline_s: float) -> dict[str, Any]:
        """Warm-restart rank and detokenizer processes under the live HTTP port.

        Drains in-flight requests under the writer lock, stops the watchdog,
        sends ``ShutdownReq``, reaps old processes, respawns the next generation
        on the main thread, waits for readiness under ``deadline_s``, restarts
        the watchdog, resumes serving, and returns the fresh ``scheduler_info``.
        """

    @abstractmethod
    def update_scheduler_info(self, scheduler_info: dict[str, Any]) -> None:
        """Publish new ``scheduler_info`` reported by restarted ranks."""


class EventLoopSupervisor(Protocol):
    """Contract for Part 5.1 event-loop re-entry (``role_switch.py`` / ``scheduler.py``)."""

    def run_event_loop_supervisor(
        self, scheduler: Any, dispatch_once: Callable[[Any], None]
    ) -> None:
        """Re-enter ``dispatch_once(scheduler)`` whenever a Runtime swap requests restart."""
        ...


def reap_processes(processes: list[Any], *, timeout_s: float = 30.0) -> None:
    """Wait for exiting rank/detokenizer processes and escalate to SIGKILL if needed."""
    _ = (processes, timeout_s)
    raise NotImplementedError(
        "process reaping for warm restart lands with sgl-project/sglang#55337 Part 2.1"
    )
