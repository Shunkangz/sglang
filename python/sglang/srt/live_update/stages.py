# SPDX-License-Identifier: Apache-2.0
"""Model Forward stage controller interface (Parts 2.4, 3.3, 3.4).

Owns teardown, derived-cache reset, rebuild, and cold-start equivalence checks
for the Model Forward layer (``ModelRunner`` and ``cuda_graph_setup.py``):
  * Release both decode and prefill CUDA graphs together with their shared pool.
  * Reset derived caches (lazily resolved ``BaseFusedOp`` dispatch targets,
    kernel selector memos, warmup flags, Triton load watch).
  * Re-run attention backend initialization (when edited code ran in
    ``Stage.BACKENDS``) and recapture all CUDA graphs.
  * Verify weight storages never moved (reusing ``ModelStorageManifest``) and
    no stale backend or graph runner survived outside ``ModelRunner``.
  * Compute the forward-code digest guarding saved CUDA graph archives (Part 2.4).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Optional, Sequence

from sglang.srt.live_update.schema import KernelBuildArtifact

if TYPE_CHECKING:
    from sglang.srt.live_update.recorder import StageRecorder
    from sglang.srt.live_update.source_tree import SourceTree


class ForwardStageController(ABC):
    """Per-rank Model Forward teardown, rebuild, and verification boundary."""

    @abstractmethod
    def recorded_graph_memory_bytes(self) -> Optional[int]:
        """Device memory footprint of currently captured graphs, for ``check``."""

    @abstractmethod
    def capture_weight_storage_manifest(self) -> Any:
        """Snapshot Weight-layer tensor storages before teardown (Part 3.4)."""

    @abstractmethod
    def verify_weight_storages_unchanged(self, manifest: Any) -> list[str]:
        """Return parameter/buffer names whose storage changed; empty list = pass."""

    @abstractmethod
    def capture_replaceable_refs(self, *, include_backends: bool) -> list[Any]:
        """Capture weak references to objects the stage rebuild will replace.

        Covers decode/prefill graph runners, the eager runner, and (when
        ``include_backends`` is True) attention backends.
        """

    @abstractmethod
    def verify_no_stale_refs(self, refs: Sequence[Any]) -> list[str]:
        """Unfreeze GC, collect, and report any weakref still alive outside ``ModelRunner``."""

    @abstractmethod
    def release_all_graphs(self) -> float:
        """Release decode and prefill CUDA graphs and their shared pool (Part 3.3).

        Returns elapsed seconds. Once called, commit has passed the point of no
        return: any later error triggers rank abort and warm-restart recovery.
        """

    @abstractmethod
    def reset_derived_caches(self) -> None:
        """Reset dispatch memos, warmup flags, and load-watch guards before recapture."""

    @abstractmethod
    def rerun_attention_backends(self) -> float:
        """Re-run ``Scheduler.init_all_attention_backends``; returns elapsed seconds."""

    @abstractmethod
    def recapture_all_graphs(self) -> float:
        """Re-run kernel warmup and ``Scheduler.init_all_cuda_graphs``; returns elapsed seconds."""

    @abstractmethod
    def run_probation_warmup(self) -> None:
        """Run deterministic probation check before publishing the new digest (Part 3.4)."""


def compute_forward_code_digest(
    source_tree: SourceTree,
    recorder: StageRecorder,
    *,
    loaded_kernels: Sequence[KernelBuildArtifact] = (),
) -> str:
    """Digest of forward-layer Python code and loaded kernel builds (Part 2.4).

    Recorded beside saved CUDA graph archives (``foundry_adapter.py``) so a
    stale archive is never restored after a forward-code or kernel edit.
    """
    _ = (source_tree, recorder, loaded_kernels)
    raise NotImplementedError(
        "forward-code digest for saved graphs lands with sgl-project/sglang#55337 Part 2.4"
    )
