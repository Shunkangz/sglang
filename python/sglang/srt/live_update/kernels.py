"""Kernel builds: made aside at prepare while the engine serves, switched in at commit (Part 4).

A kernel family without an adapter takes the warm restart. Prebuilt packages
(sgl-kernel, FA3, FlashMLA, DeepGEMM, AOT cubins) take a full restart.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import ast
from collections import defaultdict
from concurrent.futures import Future
from contextlib import nullcontext
import hashlib
import linecache
import logging
from pathlib import Path
import sys
import types
from typing import Any, NamedTuple, Optional, Sequence
import weakref

import msgspec

from sglang.srt.live_update.source_tree import SourceTree


class KernelBuild(msgspec.Struct, frozen=True, kw_only=True):
    name: str  # what the engine loads the kernel by (rel_path or kernel key)
    path: str  # source or built artifact path ("" for baseline)
    digest: str  # binary/source digest verified on activation
    family: str = ""
    is_baseline: bool = False


def validate_kernel_builds(
    builds: Sequence[KernelBuild], *, allow_baseline: bool = False
) -> None:
    """Validate ``builds`` have unique non-empty names, digests, and library paths."""
    seen: set[str] = set()
    for b in builds:
        if not b.name or not b.digest:
            raise RuntimeError(f"Incomplete KernelBuild: {b}")
        if b.name in seen:
            raise RuntimeError(f"Duplicate KernelBuild for {b.name!r}")
        seen.add(b.name)
        if b.is_baseline and not allow_baseline:
            raise RuntimeError(
                f"Prepared KernelBuild {b.name!r} cannot set is_baseline=True"
            )
        if not b.is_baseline and not b.path:
            raise RuntimeError(f"Non-baseline KernelBuild {b.name!r} missing path")


class KernelAdapter(ABC):
    """One kernel family: Triton JIT, SGLang JIT CUDA kernels, or CuTe DSL."""

    family: str = ""

    @abstractmethod
    def owns(self, path: str) -> bool:
        """Whether ``path`` in the engine tree is a source or header of this family."""

    @abstractmethod
    def prepare(
        self,
        staged_tree: SourceTree,
        changed_paths: Sequence[str],
        active_kernels: Sequence[str],
    ) -> list[KernelBuild]:
        """Validate/build every specialization in ``active_kernels`` affected by ``changed_paths``."""

    @abstractmethod
    def activate(self, builds: Sequence[KernelBuild]) -> list[KernelBuild]:
        """Switch to ``builds`` on this rank and return previous bindings for rollback."""

    @abstractmethod
    def verify(self, builds: Sequence[KernelBuild]) -> None:
        """Raise if any specialization in ``builds`` is not bound to ``digest``."""

    def release(self, builds: Sequence[KernelBuild]) -> list[KernelBuild]:
        """Release host/Python-side resources for retired ``builds`` and return
        the ones released.

        Called only for builds that are neither active, kept for rollback, nor
        referenced by any captured CUDA graph. Adapters MUST NOT call
        ``dlclose`` on CUDA shared libraries in-process, because the CUDA
        driver/runtime retains global state for loaded device code; leave CUDA
        ``.so`` modules pinned until a warm restart frees them. Default is a
        no-op returning ``[]``.
        """
        return []


def _rel_to_mod_name(rel_path: str) -> str:
    if rel_path.endswith("/__init__.py"):
        return "sglang." + rel_path[: -len("/__init__.py")].replace("/", ".")
    return "sglang." + rel_path[:-3].replace("/", ".")


def _is_triton_jit_obj(obj: Any) -> bool:
    """Identify Triton JIT wrapper objects strictly by concrete type name so scanning
    module globals never invokes ``__getattr__`` on ``LazyImport`` proxies."""
    return type(obj).__name__ in (
        "JITFunction",
        "Autotuner",
        "Heuristics",
        "CachedKernel",
    )


def _collect_triton_chain(obj: Any) -> list[Any]:
    chain: list[Any] = []
    cur = obj
    while cur is not None and _is_triton_jit_obj(cur):
        chain.append(cur)
        if hasattr(cur, "_fn_name") or not hasattr(cur, "fn"):
            break
        cur = cur.fn
    return chain


def _copy_jit_dict_in_place(
    dst_obj: Any, src_obj: Any, mod_dict: dict[str, Any]
) -> None:
    """Copy Triton state while preserving live identity, hooks, and bound methods."""
    if dst_obj is not src_obj:
        saved_hooks = list(getattr(dst_obj, "pre_run_hooks", ()) or ())
        dst_obj.__dict__.clear()
        dst_obj.__dict__.update(src_obj.__dict__)
        if saved_hooks and callable(getattr(dst_obj, "add_pre_run_hook", None)):
            cur_hooks = getattr(dst_obj, "pre_run_hooks", None)
            for hk in saved_hooks:
                if not cur_hooks or hk not in cur_hooks:
                    dst_obj.add_pre_run_hook(hk)

        for k, v in list(dst_obj.__dict__.items()):
            if isinstance(v, types.MethodType) and v.__self__ is src_obj:
                setattr(dst_obj, k, types.MethodType(v.__func__, dst_obj))
            elif (
                isinstance(v, defaultdict)
                and isinstance(v.default_factory, types.MethodType)
                and v.default_factory.__self__ is src_obj
            ):
                rebound_dd: defaultdict[Any, Any] = defaultdict(
                    types.MethodType(v.default_factory.__func__, dst_obj)
                )
                rebound_dd.update(v)
                setattr(dst_obj, k, rebound_dd)

    _rebind_jit_globals(dst_obj, mod_dict)


def _rebind_jit_globals(dst_obj: Any, mod_dict: dict[str, Any]) -> None:
    """Bind kernel functions and callbacks to the live module's globals."""
    target_mod_name = mod_dict.get("__name__")

    def _rebind_fn(fn_cand: Any, *, reuse_named_helper: bool = True) -> Any:
        if (
            isinstance(fn_cand, types.FunctionType)
            and fn_cand.__module__ == target_mod_name
            and fn_cand.__globals__ is not mod_dict
        ):
            if (
                reuse_named_helper
                and fn_cand.__name__ != "<lambda>"
                and "." not in fn_cand.__qualname__
                and isinstance(mod_dict.get(fn_cand.__name__), types.FunctionType)
            ):
                return mod_dict[fn_cand.__name__]
            rf = types.FunctionType(
                fn_cand.__code__,
                mod_dict,
                fn_cand.__name__,
                fn_cand.__defaults__,
                fn_cand.__closure__,
            )
            rf.__qualname__ = fn_cand.__qualname__
            rf.__kwdefaults__ = fn_cand.__kwdefaults__
            rf.__annotations__ = dict(getattr(fn_cand, "__annotations__", {}) or {})
            return rf
        return fn_cand

    for k, v in list(dst_obj.__dict__.items()):
        if k in ("fn", "base_fn") and isinstance(v, types.FunctionType):
            setattr(dst_obj, k, _rebind_fn(v, reuse_named_helper=False))
        elif k == "values" and isinstance(v, dict):
            setattr(dst_obj, k, {hk: _rebind_fn(hfn) for hk, hfn in v.items()})
        elif k in (
            "early_config_prune",
            "perf_model",
            "pre_hook",
            "post_hook",
            "do_bench",
        ) and isinstance(v, types.FunctionType):
            setattr(dst_obj, k, _rebind_fn(v))
        elif k == "configs" and isinstance(v, list):
            for cfg in v:
                ph = getattr(cfg, "pre_hook", None)
                if isinstance(ph, types.FunctionType):
                    cfg.pre_hook = _rebind_fn(ph)


def _clear_triton_runtime_caches(jit_obj: Any) -> None:
    for node in _collect_triton_chain(jit_obj):
        for cname in ("cache", "kernel_cache"):
            c = getattr(node, cname, None)
            if hasattr(c, "clear"):
                c.clear()
        dc = getattr(node, "device_caches", None)
        if isinstance(dc, dict):
            dc.clear()
        # Reset Triton 3.8's memoized dependency hash to None (never delete `hash`,
        # which Triton 3.8's `cache_key` reads directly!) so unchanged callers re-hash
        # updated cross-file device helpers instead of reloading stale disk binaries.
        if "_hash" in getattr(node, "__dict__", {}):
            node._hash = None
        if "hash" in getattr(node, "__dict__", {}):
            node.hash = None


def snapshot_triton_compiled_kernels() -> list[Any]:
    """Pin currently compiled Triton kernel handles so Python GC cannot unload
    ``CUmodule``s referenced by a stashed CUDA Graph after cache clear."""
    pinned: list[Any] = []
    seen: set[int] = set()
    candidates: list[Any] = []
    try:
        from triton.runtime.jit import _triton_jit_function_registry

        candidates.extend(_triton_jit_function_registry.values())
    except Exception:
        pass
    for mname, mod in list(sys.modules.items()):
        if not mname.startswith("sglang.") or type(mod) is not types.ModuleType:
            continue
        candidates.extend(list(mod.__dict__.values()))
    for val in candidates:
        if not _is_triton_jit_obj(val) or id(val) in seen:
            continue
        seen.add(id(val))
        for node in _collect_triton_chain(val):
            for cname in ("cache", "kernel_cache"):
                c = getattr(node, cname, None)
                if isinstance(c, dict) and c:
                    pinned.append(dict(c))
            dc = getattr(node, "device_caches", None)
            if isinstance(dc, dict) and dc:
                pinned.append(
                    {
                        k: (
                            tuple(dict(x) if isinstance(x, dict) else x for x in v)
                            if isinstance(v, tuple)
                            else v
                        )
                        for k, v in dc.items()
                    }
                )
    return pinned


_TRITON_ARTIFACTS: dict[str, weakref.WeakValueDictionary] = defaultdict(
    weakref.WeakValueDictionary
)
_TRITON_BUILD_ARTIFACTS: dict[
    tuple[str, str], weakref.WeakValueDictionary
] = defaultdict(weakref.WeakValueDictionary)


def observe_triton_compiled_kernel(jit_obj: Any, compiled: Any) -> None:
    """Record a loaded Triton ``CompiledKernel`` for graph module ownership & safe pinning."""
    fn_handle = getattr(compiled, "function", None)
    if not fn_handle:
        return
    try:
        func_int = int(fn_handle)
    except (TypeError, ValueError):
        return
    if not func_int:
        return
    mod_name = getattr(getattr(jit_obj, "fn", None), "__module__", "") or getattr(
        jit_obj, "__module__", ""
    )
    if not mod_name or not mod_name.startswith("sglang."):
        return
    try:
        _TRITON_ARTIFACTS[mod_name][func_int] = compiled
        mod_obj = sys.modules.get(mod_name)
        digest = getattr(mod_obj, "_lu_triton_digest", "") or "baseline"
        _TRITON_BUILD_ARTIFACTS[(mod_name, digest)][func_int] = compiled
    except TypeError:
        pass


def _clear_all_sglang_triton_caches() -> int:
    """Clear compiled Triton specializations across all loaded ``sglang.*`` modules so
    unchanged caller kernels (e.g. ``mla_buffer.py`` calling ``paged_rows.py``) recompile
    against updated device helpers before CUDA Graph recapture."""
    cleared = 0
    seen: set[int] = set()
    for mname, mod in list(sys.modules.items()):
        if not mname.startswith("sglang.") or type(mod) is not types.ModuleType:
            continue
        for val in list(mod.__dict__.values()):
            if _is_triton_jit_obj(val) and id(val) not in seen:
                seen.add(id(val))
                _clear_triton_runtime_caches(val)
                cleared += 1
    rec_mod = sys.modules.get("sglang.srt.live_update.recorder")
    if rec_mod is not None and hasattr(rec_mod, "clear_triton_launch_cache"):
        rec_mod.clear_triton_launch_cache()
    return cleared


class _MoeWarmup(NamedTuple):
    tx_id: str
    previous: KernelBuild
    build: KernelBuild
    source: bytes
    future: Future


class TritonKernelAdapter(KernelAdapter):
    """Live rebinding adapter for ``@triton.jit`` kernels in ``kernels/`` and ``srt/``."""

    family: str = "triton.jit"
    moe_path = "kernels/ops/moe/fused_moe_triton_kernels.py"

    def __init__(self) -> None:
        self._saved_state: dict[tuple[str, str], dict[str, Any]] = {}
        self._pinned_builds: dict[tuple[str, str], dict[int, Any]] = {}
        self._logical_builds: dict[str, KernelBuild] = {}
        self._last_op_impls: dict[str, Any] = {}
        self._last_unused_modules: tuple[int, ...] = ()
        self._tx_seq = 0
        self._warmup: Optional[_MoeWarmup] = None
        self._staged_tx: Optional[str] = None

    @staticmethod
    def _probe_sources(old, new):
        source = Path(old.path).read_bytes()
        raw = Path(new.path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != new.digest or (
            not old.is_baseline and hashlib.sha256(source).hexdigest() != old.digest
        ):
            raise ValueError("Triton build digest changed before probe")
        return source, raw

    def warmup_pending(self) -> bool:
        return self._warmup is not None and not self._warmup.future.done()

    def poll_warmup(self) -> bool:
        """Surface compiler failures on the rank before reporting readiness."""
        if self.warmup_pending():
            return True
        if self._warmup is not None:
            try:
                self._warmup.future.result()
            except Exception:
                self._warmup = None
                raise
        return False

    def prepare_moe(self, tx_id, build, entries):
        """One speculative candidate per rank, never a cached graph verdict."""
        from sglang.srt.live_update.cuda_graph.triton_moe import start_moe_warmup

        if self.warmup_pending():
            raise RuntimeError("previous Triton warmup still running")
        self._warmup = None
        self._staged_tx = None
        if build.name != self.moe_path or build.family != self.family:
            return
        (old,) = self.snapshot_bindings([build])
        source, raw = self._probe_sources(old, build)
        future = start_moe_warmup(source, raw, build.path, build.digest, entries)
        self._warmup = _MoeWarmup(tx_id, old, build, source, future)

    def stage_bindings(self, tx_id, builds):
        # Only a matching, quiesced preflight may consume the warmed wrappers.
        if (
            self._warmup
            and self._warmup.tx_id == tx_id
            and list(builds) == [self._warmup.build]
        ):
            self._staged_tx = tx_id
        else:
            self._staged_tx = None
            self._warmup = None

    def discard_staged_bindings(self, tx_id):
        if self._staged_tx == tx_id:
            self._staged_tx = None
        if (
            self._warmup is not None
            and self._warmup.tx_id == tx_id
            and not self.warmup_pending()
        ):
            self._warmup = None

    def _take_candidate(self, old, new, source):
        if self._warmup is None or self.warmup_pending():
            return None
        tx_id, previous, build, original, future = self._warmup
        self._warmup = None
        if (tx_id, previous, build, original) != (self._staged_tx, old, new, source):
            return None
        return future.result()

    def owns(self, path: str) -> bool:
        return path.endswith(".py") and path.startswith(
            ("kernels/", "srt/layers/", "srt/models/")
        )

    def prepare(
        self,
        *,
        staged_tree: SourceTree,
        changed_paths: Sequence[str],
        active_kernels: Sequence[str],
    ) -> list[KernelBuild]:
        out: list[KernelBuild] = []
        root = Path(staged_tree.root)
        for rel in changed_paths:
            if not self.owns(rel):
                continue
            fp = root / rel
            raw = fp.read_bytes()
            ast.parse(raw.decode("utf-8"), filename=str(fp))
            digest = hashlib.sha256(raw).hexdigest()
            out.append(
                KernelBuild(
                    name=rel,
                    path=str(fp),
                    digest=digest,
                    family=self.family,
                )
            )
        return out

    def activate(self, builds: Sequence[KernelBuild]) -> list[KernelBuild]:
        try:
            from triton.runtime.jit import _triton_jit_function_registry
        except Exception:
            _triton_jit_function_registry = None

        replaced: list[KernelBuild] = []
        for kb in builds:
            if kb.family and kb.family != self.family:
                continue
            mod_name = _rel_to_mod_name(kb.name)
            mod_obj = sys.modules.get(mod_name)
            if mod_obj is None:
                replaced.append(
                    KernelBuild(
                        name=kb.name,
                        path="",
                        digest="unloaded",
                        family=self.family,
                        is_baseline=True,
                    )
                )
                continue

            mod_file = getattr(mod_obj, "__file__", kb.path) or kb.path

            if kb.is_baseline and (kb.name, kb.digest) in self._saved_state:
                st = self._saved_state.pop((kb.name, kb.digest))
                prev_lc = st.get("linecache")
                if prev_lc is None:
                    linecache.cache.pop(mod_file, None)
                else:
                    linecache.cache[mod_file] = prev_lc
                for chain_obj, saved_dict in st.get("chains", ()):
                    _copy_jit_dict_in_place(
                        chain_obj,
                        types.SimpleNamespace(**saved_dict),
                        mod_obj.__dict__,
                    )
                    _clear_triton_runtime_caches(chain_obj)
                for attr, old_val in st.get("replaced_attrs", ()):
                    cur_v = getattr(mod_obj, attr, None)
                    setattr(mod_obj, attr, old_val)
                    if cur_v is not None:
                        for m in list(sys.modules.values()):
                            if (
                                isinstance(m, types.ModuleType)
                                and getattr(m, attr, None) is cur_v
                            ):
                                setattr(m, attr, old_val)
                for attr in st.get("added_attrs", ()):
                    if hasattr(mod_obj, attr):
                        delattr(mod_obj, attr)
                if _triton_jit_function_registry is not None and "registry" in st:
                    pfx = f"{mod_name}:"
                    for rk in [
                        k
                        for k in list(_triton_jit_function_registry)
                        if k.startswith(pfx)
                    ]:
                        _triton_jit_function_registry.pop(rk, None)
                    _triton_jit_function_registry.update(st["registry"])
                prev_d = st.get("prev_digest", "")
                setattr(mod_obj, "_lu_triton_digest", prev_d)
                if prev_d:
                    self._logical_builds[kb.name] = KernelBuild(
                        name=kb.name,
                        path=mod_file,
                        digest=prev_d,
                        family=self.family,
                        is_baseline=False,
                    )
                else:
                    self._logical_builds.pop(kb.name, None)
                # Pin compiled artifacts before clearing caches so live/stashed graphs keep valid CUmodules.
                if _TRITON_ARTIFACTS.get(mod_name):
                    self._pinned_builds.setdefault((kb.name, kb.digest), {}).update(
                        _TRITON_ARTIFACTS[mod_name]
                    )
                _clear_all_sglang_triton_caches()
                continue

            # Support both staged kb.path (direct unit tests) and committed mod_file
            # (after LiveUpdateManager._commit_live discards staged_tree and writes source_tree)!
            src_path = (
                Path(kb.path) if kb.path and Path(kb.path).is_file() else Path(mod_file)
            )
            raw_bytes = src_path.read_bytes()
            if kb.digest and hashlib.sha256(raw_bytes).hexdigest() != kb.digest:
                raise RuntimeError(
                    f"Triton source {src_path} digest mismatch before activate"
                )
            new_src = raw_bytes.decode("utf-8")
            prev_lc = linecache.cache.get(mod_file)
            prev_digest_before = getattr(mod_obj, "_lu_triton_digest", "") or "baseline"
            prev_reg = (
                {
                    k: v
                    for k, v in _triton_jit_function_registry.items()
                    if k.startswith(f"{mod_name}:")
                }
                if _triton_jit_function_registry is not None
                else {}
            )
            linecache.cache[mod_file] = (
                len(new_src),
                None,
                new_src.splitlines(keepends=True),
                mod_file,
            )

            ns: dict[str, Any] = {
                "__name__": mod_name,
                "__file__": mod_file,
                "__package__": getattr(
                    mod_obj, "__package__", mod_name.rsplit(".", 1)[0]
                ),
            }
            exec(compile(new_src, mod_file, "exec", dont_inherit=True), ns)

            saved_chains: list[tuple[Any, dict[str, Any]]] = []
            replaced_attrs: list[tuple[str, Any]] = []
            added_attrs: list[str] = []

            for attr, new_val in ns.items():
                if not _is_triton_jit_obj(new_val):
                    continue
                old_val = getattr(mod_obj, attr, None)
                new_chain = _collect_triton_chain(new_val)
                old_chain = (
                    _collect_triton_chain(old_val) if old_val is not None else []
                )
                if (
                    old_val is not None
                    and len(old_chain) == len(new_chain)
                    and [type(x) for x in old_chain] == [type(x) for x in new_chain]
                ):
                    for oc, nc in zip(old_chain, new_chain):
                        saved_chains.append((oc, dict(oc.__dict__)))
                        _copy_jit_dict_in_place(oc, nc, mod_obj.__dict__)
                    # Re-link wrapper chain (`Autotuner -> Heuristics -> JITFunction`) so
                    # outer wrappers stay bound to the live inner objects (preserving
                    # `pre_run_hooks`, `_triton_jit_function_registry`, and live identity).
                    inner_fn = getattr(old_chain[-1], "fn", None)
                    for idx in range(len(old_chain) - 1):
                        old_chain[idx].fn = old_chain[idx + 1]
                        if (
                            hasattr(old_chain[idx], "base_fn")
                            and isinstance(inner_fn, types.FunctionType)
                        ):
                            old_chain[idx].base_fn = inner_fn
                    _clear_triton_runtime_caches(old_val)
                    if _triton_jit_function_registry is not None:
                        inner = old_chain[-1]
                        new_inner = new_chain[-1]
                        for rk, rv in list(_triton_jit_function_registry.items()):
                            if rv is new_inner:
                                _triton_jit_function_registry[rk] = inner
                        _triton_jit_function_registry[f"{mod_name}:{attr}"] = inner
                else:
                    if old_val is not None:
                        replaced_attrs.append((attr, old_val))
                    else:
                        added_attrs.append(attr)
                    for nc in new_chain:
                        _rebind_jit_globals(nc, mod_obj.__dict__)
                    setattr(mod_obj, attr, new_val)
                    if old_val is not None:
                        for m in list(sys.modules.values()):
                            if (
                                isinstance(m, types.ModuleType)
                                and getattr(m, attr, None) is old_val
                            ):
                                setattr(m, attr, new_val)

            # Deterministic rank-identical & monotonic undo digest (collision-free across A->B->A->B!)
            self._tx_seq += 1
            old_tag = f"prev_{self._tx_seq}_{kb.digest[:12]}_{prev_digest_before[:12]}"
            self._saved_state[(kb.name, old_tag)] = {
                "linecache": prev_lc,
                "chains": saved_chains,
                "replaced_attrs": replaced_attrs,
                "added_attrs": added_attrs,
                "registry": prev_reg,
                "prev_digest": getattr(mod_obj, "_lu_triton_digest", ""),
            }
            # Pin previously compiled Triton kernels BEFORE cache clear so live graphs /
            # undo receipts never lose their CUmodules to Python GC (`CompiledKernel.__del__`).
            prev_artifacts = dict(
                _TRITON_BUILD_ARTIFACTS.get((mod_name, prev_digest_before), {})
            )
            if mod_name in _TRITON_ARTIFACTS:
                prev_artifacts.update(dict(_TRITON_ARTIFACTS[mod_name]))
            if prev_artifacts:
                existing = self._pinned_builds.setdefault(
                    (kb.name, prev_digest_before), {}
                )
                existing.update(prev_artifacts)

            setattr(mod_obj, "_lu_triton_digest", kb.digest)
            self._logical_builds[kb.name] = kb
            _clear_all_sglang_triton_caches()
            replaced.append(
                KernelBuild(
                    name=kb.name,
                    path="",
                    digest=old_tag,
                    family=self.family,
                    is_baseline=True,
                )
            )
        return replaced

    def verify(self, builds: Sequence[KernelBuild]) -> None:
        for kb in builds:
            if kb.is_baseline or (kb.family and kb.family != self.family):
                continue
            mod_name = _rel_to_mod_name(kb.name)
            mod_obj = sys.modules.get(mod_name)
            if mod_obj is None:
                continue
            actual = getattr(mod_obj, "_lu_triton_digest", "")
            if actual != kb.digest:
                raise RuntimeError(
                    f"Triton kernel module {mod_name} digest mismatch: {actual!r} != {kb.digest!r}"
                )

    # ------------------------------------------------------------------
    # PR #57046 CUDA Graph reuse & artifact lifetime integration
    # ------------------------------------------------------------------

    def snapshot_bindings(self, builds: Sequence[KernelBuild]) -> list[KernelBuild]:
        out: list[KernelBuild] = []
        for kb in builds:
            if kb.family and kb.family != self.family:
                continue
            mod_name = _rel_to_mod_name(kb.name)
            mod_obj = sys.modules.get(mod_name)
            cur_digest = (
                (getattr(mod_obj, "_lu_triton_digest", "") or "baseline")
                if mod_obj is not None
                else "unloaded"
            )
            out.append(
                KernelBuild(
                    name=kb.name,
                    path=getattr(mod_obj, "__file__", "") or ""
                    if mod_obj is not None
                    else "",
                    digest=cur_digest,
                    family=self.family,
                    is_baseline=(cur_digest in ("baseline", "unloaded")),
                )
            )
        return out

    def retire_undo_token(self, name: str, digest: str) -> None:
        self._saved_state.pop((name, digest), None)

    def loaded_inventory(self) -> dict[KernelBuild, Optional[int]]:
        inv: dict[KernelBuild, Optional[int]] = {}
        for (rel, dig), _arts in self._pinned_builds.items():
            inv[
                KernelBuild(
                    name=rel,
                    path=rel,
                    digest=dig,
                    family=self.family,
                    is_baseline=(dig == "baseline"),
                )
            ] = None
        for rel, kb in self._logical_builds.items():
            inv[kb] = None
        return inv

    def active_builds(self) -> list[KernelBuild]:
        return list(self._logical_builds.values())

    def graph_communication(self, build: KernelBuild):
        from sglang.srt.live_update.cuda_graph.spec import (
            KernelCommunication,
            is_collective,
        )

        if build.family and build.family != self.family:
            return KernelCommunication.UNKNOWN
        if is_collective(build.name):
            return KernelCommunication.UNKNOWN
        return KernelCommunication.LOCAL

    def graph_kernels(self, builds: Sequence[KernelBuild]) -> list[Any]:
        from sglang.srt.live_update.cuda_graph import driver
        from sglang.srt.live_update.cuda_graph.spec import KernelRef

        if not driver.available():
            return []
        refs: list[KernelRef] = []
        seen: set[int] = set()
        for kb in builds:
            if kb.family and kb.family != self.family:
                continue
            mod_name = _rel_to_mod_name(kb.name)
            # Union ALL live artifacts for this build (never let an older pinned snapshot
            # shadow newly recompiled CUfunctions after rollback!).
            arts: dict[int, Any] = {}
            arts.update(self._pinned_builds.get((kb.name, kb.digest), {}))
            arts.update(_TRITON_BUILD_ARTIFACTS.get((mod_name, kb.digest), {}))
            if mod_name in _TRITON_ARTIFACTS:
                mod_obj = sys.modules.get(mod_name)
                cur_d = (
                    (getattr(mod_obj, "_lu_triton_digest", "") or "baseline")
                    if mod_obj is not None
                    else ""
                )
                if cur_d == kb.digest:
                    arts.update(dict(_TRITON_ARTIFACTS[mod_name]))
            for func_int in arts:
                if func_int and func_int not in seen:
                    try:
                        refs.append(
                            KernelRef(name=driver.func_name(func_int), func=func_int)
                        )
                        seen.add(func_int)
                    except Exception:
                        continue
        return refs

    def graph_swaps(
        self,
        previous: Sequence[KernelBuild],
        builds: Sequence[KernelBuild],
        *,
        communication: Any,
        group: Any = None,
        active_entries: Optional[Sequence[Any]] = None,
    ) -> Optional[list[Any]]:
        """Probe only the two local MoE entry points, never arbitrary module initializers."""
        from sglang.srt.live_update.cuda_graph.spec import (
            GraphUpdateRefused,
            KernelCommunication,
        )
        from sglang.srt.live_update.cuda_graph.triton_moe import (
            MOE_PATH,
            build_triton_moe_swaps,
            staged_moe_kernels,
        )

        self._last_op_impls = {}
        self._last_unused_modules = ()
        if (
            communication is not KernelCommunication.LOCAL
            or len(previous) != 1
            or len(builds) != 1
            or previous[0].name != MOE_PATH
            or builds[0].name != MOE_PATH
            or not active_entries
            or self.snapshot_bindings(builds) != list(previous)
        ):
            return None
        old, new = previous[0], builds[0]
        try:
            source, raw = self._probe_sources(old, new)
            prepared = self._take_candidate(old, new, source)
            logging.getLogger(__name__).info(
                "Triton MoE graph candidate: prepared=%s", prepared is not None
            )
            scope = (
                nullcontext(prepared)
                if prepared is not None
                else staged_moe_kernels(source, raw, new.path, new.digest)
            )
            with scope as candidate:
                swaps, owners = build_triton_moe_swaps(
                    path=new.name,
                    old_source=source,
                    new_source=raw,
                    candidate=candidate,
                    entries=active_entries,
                    communication=communication,
                )
        except (
            GraphUpdateRefused,
            OSError,
            SyntaxError,
            TypeError,
            ValueError,
            KeyError,
            AttributeError,
        ) as exc:
            logging.getLogger(__name__).info("Triton graph reuse refused: %s", exc)
            return None
        # Candidate launchers disappear after preflight. Graph GC, not activation
        # or cache eviction, decides when the corresponding CUmodules can unload.
        self._pinned_builds.setdefault((new.name, new.digest), {}).update(owners)
        return swaps

    def consume_graph_swap_extras(self) -> tuple[dict[str, Any], tuple[int, ...]]:
        return dict(self._last_op_impls), tuple(self._last_unused_modules)

    def release(self, builds: Sequence[KernelBuild]) -> list[KernelBuild]:
        """Drop pinned Triton ``CompiledKernel`` refs so Triton's own ``__del__`` unloads CUmodules."""
        import gc

        released: list[KernelBuild] = []
        for kb in builds:
            if kb.is_baseline or (kb.family and kb.family != self.family):
                continue
            mod_name = _rel_to_mod_name(kb.name)
            mod_obj = sys.modules.get(mod_name)
            if mod_obj is not None and getattr(mod_obj, "_lu_triton_digest", "") == kb.digest:
                continue
            removed_pin = self._pinned_builds.pop((kb.name, kb.digest), None)
            removed_ba = _TRITON_BUILD_ARTIFACTS.pop((mod_name, kb.digest), None)
            dropped_funcs = set(removed_pin or ()) | set(removed_ba or ())
            if mod_name in _TRITON_ARTIFACTS and dropped_funcs:
                wmap = _TRITON_ARTIFACTS[mod_name]
                for f_int in dropped_funcs:
                    wmap.pop(f_int, None)
            if removed_pin is not None or removed_ba is not None:
                del removed_pin, removed_ba
                released.append(kb)
        if released:
            gc.collect()
        return released
