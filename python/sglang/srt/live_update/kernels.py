# SPDX-License-Identifier: Apache-2.0
"""Native kernel live-update interfaces (Part 4: 4.1, 4.2, 4.3).

Edited native kernels are compiled in a subprocess from a staging copy during
``prepare`` while the engine keeps serving, published at immutable digest-named
paths (never overwritten, never unloaded, built with ``-fno-gnu-unique``), and
switched in at ``commit`` with zero compilation during the pause.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional, Sequence

from sglang.srt.live_update.schema import (
    KernelBuildArtifact,
    KernelBuildError,
    KernelBuildSpec,
    KernelFamily,
)

if TYPE_CHECKING:
    from sglang.srt.live_update.source_tree import SourceTree

DEFAULT_KERNEL_BUILD_CAP = 32


class KernelAdapter(ABC):
    """Per-family adapter for source-built native kernels."""

    @property
    @abstractmethod
    def family(self) -> KernelFamily:
        """Kernel family handled by this adapter."""

    @property
    def build_count_cap(self) -> int:
        """Max loaded builds per process before escalating to a warm restart."""
        return DEFAULT_KERNEL_BUILD_CAP

    @abstractmethod
    def check_toolchain(self) -> Optional[str]:
        """Return ``None`` if toolchain requirements are met, else why family is refused."""

    @abstractmethod
    def owns_path(self, rel_path: str) -> bool:
        """True if ``rel_path`` belongs to this kernel family's source tree."""

    @abstractmethod
    def affected_builds(
        self, changed_paths: Sequence[str], source_tree: SourceTree
    ) -> list[KernelBuildSpec]:
        """Map changed source/header paths to every affected loaded specialization."""

    @abstractmethod
    def prepare_in_subprocess(
        self,
        specs: Sequence[KernelBuildSpec],
        *,
        staging_root: str,
        tree_digest: str,
        deadline_s: float,
    ) -> list[KernelBuildArtifact]:
        """Build ``specs`` from ``staging_root`` in an isolated subprocess.

        Must publish immutable digest-named ``.so`` files with ``-fno-gnu-unique``
        and return verified SHA-256 records without touching live process state.
        """

    @abstractmethod
    def activate(self, artifacts: Sequence[KernelBuildArtifact]) -> list[str]:
        """Switch the live process to ``artifacts`` during ``commit``.

        Must perform zero compilation (no nvcc/ninja). Clears factory/getter
        memos, binds resolvers exclusively to the prepared binaries, verifies
        loaded paths and digests, and returns any failure reasons (empty = pass).
        """

    @abstractmethod
    def loaded_artifacts(self) -> tuple[KernelBuildArtifact, ...]:
        """All artifacts loaded in this process (oldest first; never unloaded)."""


class SglangJitKernelAdapter(KernelAdapter):
    """SGLang JIT kernel adapter for ``kernels/jit/{csrc,include}/**`` (Part 4.1)."""

    @property
    def family(self) -> KernelFamily:
        return KernelFamily.SGLANG_JIT

    def check_toolchain(self) -> Optional[str]:
        raise NotImplementedError(
            "SGLang JIT kernel adapter lands with sgl-project/sglang#55337 Part 4.1"
        )

    def owns_path(self, rel_path: str) -> bool:
        return rel_path.startswith(("kernels/jit/csrc/", "kernels/jit/include/"))

    def affected_builds(
        self, changed_paths: Sequence[str], source_tree: SourceTree
    ) -> list[KernelBuildSpec]:
        _ = (changed_paths, source_tree)
        raise NotImplementedError(
            "SGLang JIT kernel adapter lands with sgl-project/sglang#55337 Part 4.1"
        )

    def prepare_in_subprocess(
        self,
        specs: Sequence[KernelBuildSpec],
        *,
        staging_root: str,
        tree_digest: str,
        deadline_s: float,
    ) -> list[KernelBuildArtifact]:
        _ = (specs, staging_root, tree_digest, deadline_s)
        raise NotImplementedError(
            "SGLang JIT kernel adapter lands with sgl-project/sglang#55337 Part 4.1"
        )

    def activate(self, artifacts: Sequence[KernelBuildArtifact]) -> list[str]:
        _ = artifacts
        raise NotImplementedError(
            "SGLang JIT kernel adapter lands with sgl-project/sglang#55337 Part 4.1"
        )

    def loaded_artifacts(self) -> tuple[KernelBuildArtifact, ...]:
        return ()


class FlashInferKernelAdapter(KernelAdapter):
    """FlashInfer C++ kernel adapter for engine-owned ``data/{include,csrc}`` (Part 4.2)."""

    @property
    def family(self) -> KernelFamily:
        return KernelFamily.FLASHINFER_CPP

    def check_toolchain(self) -> Optional[str]:
        raise NotImplementedError(
            "FlashInfer C++ kernel adapter lands with sgl-project/sglang#55337 Part 4.2"
        )

    def owns_path(self, rel_path: str) -> bool:
        return rel_path.startswith(("flashinfer/include/", "flashinfer/csrc/"))

    def affected_builds(
        self, changed_paths: Sequence[str], source_tree: SourceTree
    ) -> list[KernelBuildSpec]:
        _ = (changed_paths, source_tree)
        raise NotImplementedError(
            "FlashInfer C++ kernel adapter lands with sgl-project/sglang#55337 Part 4.2"
        )

    def prepare_in_subprocess(
        self,
        specs: Sequence[KernelBuildSpec],
        *,
        staging_root: str,
        tree_digest: str,
        deadline_s: float,
    ) -> list[KernelBuildArtifact]:
        _ = (specs, staging_root, tree_digest, deadline_s)
        raise NotImplementedError(
            "FlashInfer C++ kernel adapter lands with sgl-project/sglang#55337 Part 4.2"
        )

    def activate(self, artifacts: Sequence[KernelBuildArtifact]) -> list[str]:
        _ = artifacts
        raise NotImplementedError(
            "FlashInfer C++ kernel adapter lands with sgl-project/sglang#55337 Part 4.2"
        )

    def loaded_artifacts(self) -> tuple[KernelBuildArtifact, ...]:
        return ()


class TritonKernelAdapter(KernelAdapter):
    """Triton kernel adapter (Part 4.3; deferred post-v1, takes warm restart)."""

    @property
    def family(self) -> KernelFamily:
        return KernelFamily.TRITON

    def check_toolchain(self) -> Optional[str]:
        return "Triton live adapter is deferred (sgl-project/sglang#55337 Part 4.3)"

    def owns_path(self, rel_path: str) -> bool:
        _ = rel_path
        return False

    def affected_builds(
        self, changed_paths: Sequence[str], source_tree: SourceTree
    ) -> list[KernelBuildSpec]:
        _ = (changed_paths, source_tree)
        raise NotImplementedError(
            "Triton kernel adapter lands with sgl-project/sglang#55337 Part 4.3"
        )

    def prepare_in_subprocess(
        self,
        specs: Sequence[KernelBuildSpec],
        *,
        staging_root: str,
        tree_digest: str,
        deadline_s: float,
    ) -> list[KernelBuildArtifact]:
        _ = (specs, staging_root, tree_digest, deadline_s)
        raise NotImplementedError(
            "Triton kernel adapter lands with sgl-project/sglang#55337 Part 4.3"
        )

    def activate(self, artifacts: Sequence[KernelBuildArtifact]) -> list[str]:
        _ = artifacts
        raise NotImplementedError(
            "Triton kernel adapter lands with sgl-project/sglang#55337 Part 4.3"
        )

    def loaded_artifacts(self) -> tuple[KernelBuildArtifact, ...]:
        return ()


class KernelManager:
    """Coordinates registered ``KernelAdapter`` implementations across families."""

    def __init__(self, adapters: Sequence[KernelAdapter] = ()):
        self._adapters: dict[KernelFamily, KernelAdapter] = {}
        for adapter in adapters:
            if adapter.family in self._adapters:
                raise ValueError(
                    f"Duplicate kernel adapter for family {adapter.family.value!r}"
                )
            self._adapters[adapter.family] = adapter

    @property
    def adapters(self) -> tuple[KernelAdapter, ...]:
        return tuple(self._adapters.values())

    def probe_toolchains(
        self,
    ) -> tuple[frozenset[KernelFamily], dict[KernelFamily, str]]:
        """Partition registered adapters into supported families and refusal reasons."""
        supported: set[KernelFamily] = set()
        unsupported: dict[KernelFamily, str] = {}
        for family, adapter in self._adapters.items():
            reason = adapter.check_toolchain()
            if reason is None:
                supported.add(family)
            else:
                unsupported[family] = reason
        return frozenset(supported), unsupported

    def owns_path(self, rel_path: str) -> bool:
        """True if any registered adapter owns ``rel_path``."""
        return any(adapter.owns_path(rel_path) for adapter in self._adapters.values())

    def affected_builds(
        self, changed_paths: Sequence[str], source_tree: SourceTree
    ) -> tuple[list[KernelBuildSpec], list[str]]:
        """Return ``(specs, refusals)`` across adapters owning ``changed_paths``.

        Refusals cover unavailable toolchains and exceeded per-process build caps.
        """
        specs: list[KernelBuildSpec] = []
        refusals: list[str] = []
        for adapter in self._adapters.values():
            owned = [p for p in changed_paths if adapter.owns_path(p)]
            if not owned:
                continue
            reason = adapter.check_toolchain()
            if reason is not None:
                refusals.append(f"{adapter.family.value}: {reason}")
                continue
            adapter_specs = adapter.affected_builds(owned, source_tree)
            if (
                len(adapter.loaded_artifacts()) + len(adapter_specs)
                > adapter.build_count_cap
            ):
                refusals.append(
                    f"{adapter.family.value}: build count cap "
                    f"({adapter.build_count_cap}) reached; warm restart required"
                )
                continue
            specs.extend(adapter_specs)
        return specs, refusals

    def prepare(
        self,
        specs: Sequence[KernelBuildSpec],
        *,
        staging_root: str,
        tree_digest: str,
        deadline_s: float,
    ) -> list[KernelBuildArtifact]:
        """Build ``specs`` in subprocesses grouped by owning adapter."""
        by_family: dict[KernelFamily, list[KernelBuildSpec]] = {}
        for spec in specs:
            by_family.setdefault(spec.family, []).append(spec)
        artifacts: list[KernelBuildArtifact] = []
        for family, family_specs in by_family.items():
            adapter = self._adapters.get(family)
            if adapter is None:
                raise KernelBuildError(
                    f"no kernel adapter registered for {family.value}"
                )
            artifacts.extend(
                adapter.prepare_in_subprocess(
                    family_specs,
                    staging_root=staging_root,
                    tree_digest=tree_digest,
                    deadline_s=deadline_s,
                )
            )
        return artifacts

    def activate(self, artifacts: Sequence[KernelBuildArtifact]) -> list[str]:
        """Activate prepared ``artifacts`` during ``commit`` without compiling."""
        by_family: dict[KernelFamily, list[KernelBuildArtifact]] = {}
        for artifact in artifacts:
            by_family.setdefault(artifact.spec.family, []).append(artifact)
        failures: list[str] = []
        for family, family_artifacts in by_family.items():
            adapter = self._adapters.get(family)
            if adapter is None:
                failures.append(f"no kernel adapter registered for {family.value}")
                continue
            failures.extend(adapter.activate(family_artifacts))
        return failures

    def loaded_artifacts(self) -> tuple[KernelBuildArtifact, ...]:
        """Return every kernel artifact loaded across all adapters."""
        loaded: list[KernelBuildArtifact] = []
        for adapter in self._adapters.values():
            loaded.extend(adapter.loaded_artifacts())
        return tuple(loaded)
