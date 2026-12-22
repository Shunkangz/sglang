"""Native CUDA `.cu`/`.cuh` JIT KernelAdapter (`sglang.kernels.jit` / TVM-FFI).

Reuses SGLang's own Ninja + `.d` depfile + content-addressed `sgl_deps.json`
pipeline so transitive header dependencies come straight from the compiler,
compilation runs aside in a CUDA-free subprocess (`CUDA_VISIBLE_DEVICES=""`),
and rank activation atomically swaps a lightweight module/export proxy without
ever calling `dlclose` on a CUDA shared library.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Optional, Sequence

import msgspec

from sglang.srt.live_update.kernels import KernelAdapter, KernelBuild
from sglang.srt.live_update.source_tree import SourceTree

CUDA_JIT_FAMILY = "cuda_jit"
CUDA_JIT_TOKEN_PREFIX = "cuda_jit:v1:"
CUDA_JIT_INVENTORY_TOKEN = "cuda_jit:inventory:complete"
MAX_LIVE_RELOADS = 16

_OWNED_PREFIXES = ("kernels/jit/csrc/", "kernels/jit/include/")
_OWNED_SUFFIXES = (".cu", ".cuh", ".h", ".hpp", ".cc", ".cpp")


class JitManifest(msgspec.Struct, frozen=True, kw_only=True):
    """Immutable provenance manifest for one compiled `load_jit` specialization."""

    spec_id: str
    spec_json: str  # msgspec JSON of resolved BuildSpec
    deps: tuple[tuple[str, str], ...]  # (package-relative path, sha256 hex)
    digest: str  # "<build_key>:<deps_key>"
    so_path: str
    binary_sha256: str
    exports: tuple[str, ...]
    refusal: str = ""  # non-empty => fail closed to WARM_RESTART


class _ActiveBinding(msgspec.Struct, frozen=True, kw_only=True):
    module: Any
    build: KernelBuild
    manifest: JitManifest


class _CudaJitRuntimeState:
    """Rank-local pinned modules and atomic active dispatch table."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active: dict[str, _ActiveBinding] = {}
        self.resident: dict[tuple[str, str], _ActiveBinding] = {}
        self.proxies: dict[str, _LiveJitModuleProxy] = {}
        self.baseline_digests: dict[str, str] = {}
        self.module_refs: dict[tuple[str, str], list[Any]] = {}
        self.staged: dict[str, dict[str, _ActiveBinding]] = {}
        self.released_keys: set[tuple[str, str]] = set()
        self.extra_loads: int = 0
        self.hook_installed: bool = False


_RUNTIME = _CudaJitRuntimeState()


def _current_cuda_ctx_id() -> int:
    try:
        from sglang.srt.live_update.cuda_graph import driver

        if not driver.available():
            return 0
        return int(driver.ok(driver.cu.cuCtxGetCurrent(), "cuCtxGetCurrent"))
    except Exception:
        return 0


def _query_module_anchor_refs(module: Any) -> list[Any]:
    """Query a loaded CUfunction via the opt-in anchor export without launching any kernel."""
    qfn = getattr(module, "_lu_query_module_function", None)
    if not callable(qfn):
        return []
    try:
        handle = int(qfn())
        if not handle:
            return []
        from sglang.srt.live_update.cuda_graph import driver
        from sglang.srt.live_update.cuda_graph.spec import KernelRef

        if not driver.available():
            return []
        return [KernelRef(name=driver.func_name(handle), func=handle)]
    except Exception:
        return []


class _LiveJitExportProxy:
    """Stable callable for `mod.<export_name>`; survives cached-function aliases."""

    __slots__ = ("_sid", "_export")

    def __init__(self, sid: str, export: str) -> None:
        self._sid = sid
        self._export = export

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        rec = sys.modules.get("sglang.srt.live_update.recorder")
        if rec is not None and hasattr(rec, "record_cuda_jit_call"):
            rec.record_cuda_jit_call(self._sid)
        binding = _RUNTIME.active[self._sid]
        fn = getattr(binding.module, self._export)
        cg_reg_mod = sys.modules.get("sglang.srt.live_update.cuda_graph.registry")
        if cg_reg_mod is not None:
            reg = getattr(cg_reg_mod, "_REGISTRY", None)
            if reg is not None and reg.armed and reg._tags and not reg._suspended:
                return reg.record_op(
                    f"cuda_jit/{self._sid}/{self._export}", fn, *args, **kwargs
                )
        return fn(*args, **kwargs)


class _LiveJitModuleProxy:
    """Thin proxy returned by `load_jit()` when live-update provenance is armed."""

    __slots__ = ("_sid", "_exports_cache")

    def __init__(self, sid: str) -> None:
        self._sid = sid
        self._exports_cache: dict[str, _LiveJitExportProxy] = {}

    def get_function(self, name: str, query_imports: bool = False) -> Any:
        """Match `tvm_ffi.Module.get_function` without leaking raw unswappable handles."""
        binding = _RUNTIME.active.get(self._sid)
        if binding is None:
            raise AttributeError(f"CUDA JIT specialization {self._sid!r} not bound")
        if name in binding.manifest.exports:
            return self.__getattr__(name)
        raise AttributeError(
            f"Raw get_function({name!r}) outside declared exports is not supported under live update"
        )

    def __getattr__(self, name: str) -> Any:
        binding = _RUNTIME.active.get(self._sid)
        if binding is None:
            raise AttributeError(f"CUDA JIT specialization {self._sid!r} not bound")
        if name in binding.manifest.exports:
            ep = self._exports_cache.get(name)
            if ep is None:
                ep = _LiveJitExportProxy(self._sid, name)
                self._exports_cache[name] = ep
            return ep
        return getattr(binding.module, name)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_jit_path(raw: str, jit_root: str) -> str:
    pfx = jit_root.rstrip("/") + "/"
    if raw == jit_root.rstrip("/"):
        return "<kernels>"
    if raw.startswith(pfx):
        return "<kernels>/" + raw[len(pfx) :]
    if raw.startswith("-I" + pfx):
        return "-I<kernels>/" + raw[len("-I" + pfx) :]
    if raw == "-I" + jit_root.rstrip("/"):
        return "-I<kernels>"
    return raw


def _rebase_jit_path(raw: str, old_jit_root: str, new_jit_root: str) -> str:
    old_r = old_jit_root.rstrip("/")
    new_r = new_jit_root.rstrip("/")
    for flag_pfx in ("", "-I", "-L", "-isystem"):
        if raw == flag_pfx + old_r:
            return flag_pfx + new_r
        if raw.startswith(flag_pfx + old_r + "/"):
            return flag_pfx + new_r + raw[len(flag_pfx + old_r) :]
    return raw


def compute_spec_id(spec: Any, live_jit_root: Path) -> str:
    """Canonical identity of a `BuildSpec` independent of source file contents."""
    root_s = str(live_jit_root.resolve())
    payload = {
        "module_args": list(spec.module_args),
        "cpp_files": [_normalize_jit_path(p, root_s) for p in spec.cpp_files],
        "cuda_files": [_normalize_jit_path(p, root_s) for p in spec.cuda_files],
        "cpp_wrappers": [list(w) for w in spec.cpp_wrappers],
        "cuda_wrappers": [list(w) for w in spec.cuda_wrappers],
        "cflags": [_normalize_jit_path(f, root_s) for f in spec.cflags],
        "cuda_cflags": [_normalize_jit_path(f, root_s) for f in spec.cuda_cflags],
        "ldflags": [_normalize_jit_path(f, root_s) for f in spec.ldflags],
        "include_paths": [_normalize_jit_path(p, root_s) for p in spec.include_paths],
        "header_only": bool(spec.header_only),
        "cuda_units": [list(u) for u in spec.cuda_units],
        "compile_arch": (
            msgspec.to_builtins(spec.compile_arch)
            if spec.compile_arch is not None
            else None
        ),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def _read_sgl_deps(leaf_dir: Path) -> Optional[tuple[tuple[str, str], ...]]:
    deps_fp = leaf_dir / "sgl_deps.json"
    if not deps_fp.is_file():
        return None
    try:
        rows = json.loads(deps_fp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    out: list[tuple[str, str]] = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 3:
            return None
        root_tok, rel, digest = row
        if root_tok == "kernels":
            pkg_rel = "kernels/jit/" + str(rel).lstrip("/")
            out.append((pkg_rel, str(digest)))
    out.sort()
    return tuple(dict.fromkeys(out))


def make_manifest_token(sid: str, manifest_path: Path) -> str:
    return f"{CUDA_JIT_TOKEN_PREFIX}{sid}:{manifest_path}"


def parse_manifest_tokens(
    tokens: Sequence[str],
) -> tuple[bool, dict[str, Path]]:
    """Return ``(inventory_complete, {spec_id: manifest_path})`` from `loaded_kernels`."""
    complete = False
    found: dict[str, Path] = {}
    for tok in tokens:
        if tok == CUDA_JIT_INVENTORY_TOKEN:
            complete = True
            continue
        if not tok.startswith(CUDA_JIT_TOKEN_PREFIX):
            continue
        rest = tok[len(CUDA_JIT_TOKEN_PREFIX) :]
        sid, sep, mpath = rest.partition(":")
        if sid and sep and mpath:
            found[sid] = Path(mpath)
    return complete, found


def load_manifest(path: Path) -> Optional[JitManifest]:
    try:
        return msgspec.json.decode(path.read_bytes(), type=JitManifest)
    except Exception:
        return None


def _publish_manifest(out_dir: Path, manifest: JitManifest) -> Path:
    mdir = out_dir / "cuda_jit"
    mdir.mkdir(parents=True, exist_ok=True)
    raw = msgspec.json.encode(manifest)
    msha = hashlib.sha256(raw).hexdigest()[:20]
    target = mdir / f"{manifest.spec_id}_{msha}.json"
    if not target.is_file():
        tmp = mdir / f".tmp_{os.getpid()}_{msha}.json"
        tmp.write_bytes(raw)
        os.replace(tmp, target)
    return target


def _sidecar_manifest_path(so_path: Path) -> Path:
    return so_path.with_suffix(".lu_manifest.json")


def _write_manifest_atomic(target: Path, manifest: JitManifest) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = msgspec.json.encode(manifest)
    tmp = target.parent / f".tmp_{os.getpid()}_{hashlib.sha256(raw).hexdigest()[:12]}.json"
    tmp.write_bytes(raw)
    os.replace(tmp, target)
    return target


def _on_load_jit(
    spec: Any,
    build_key: str,
    published_so: Optional[Path],
    module: Any,
) -> Any:
    """Callback installed on `sglang.kernels.jit.utils.compile.loader` when armed."""
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH
    from sglang.srt.environ import envs
    from sglang.srt.live_update import recorder

    out_dir_s = recorder.get_out_dir()
    if not out_dir_s:
        return module

    sid = compute_spec_id(spec, KERNEL_PATH)

    # Never overwrite an already-active (possibly hot-swapped) specialization during
    # graph recapture before updated source files are published to disk!
    with _RUNTIME.lock:
        if sid in _RUNTIME.active and sid in _RUNTIME.proxies:
            recorder.record_cuda_jit_call(sid)
            return _RUNTIME.proxies[sid]

    exports = tuple(exp for exp, _ in spec.wrappers)
    refusal = ""
    deps: tuple[tuple[str, str], ...] = ()
    deps_key = "unknown"
    binary_sha = ""
    so_path_s = ""

    # Collect compiler-verified deps from sgl_deps.json when available (even for
    # refused specs!). If sgl_deps.json is absent, leave deps empty so plan.py
    # treats the refused specialization as untrackable and fails closed!
    parsed_deps: Optional[tuple[tuple[str, str], ...]] = None
    if published_so is not None and published_so.is_file():
        parsed_deps = _read_sgl_deps(published_so.parent)
        if parsed_deps:
            deps = parsed_deps
            leaf_name = published_so.parent.name
            deps_key = (
                leaf_name[len("deps-") :]
                if leaf_name.startswith("deps-")
                else leaf_name
            )
        binary_sha = _sha256_file(published_so)
        so_path_s = str(published_so.resolve())

    if not spec.header_only:
        refusal = "header_only=False"
    elif not exports:
        refusal = "no_exported_wrappers"
    elif (envs.SGLANG_JIT_DEBUG_TRACE.get() or "").startswith("naive"):
        refusal = "naive_debug_trace_enabled"
    elif published_so is None or not published_so.is_file():
        refusal = "missing_published_artifact"
    elif not parsed_deps:
        refusal = "missing_or_empty_sgl_deps"

    digest = f"{build_key}:{deps_key}:{binary_sha}" if binary_sha else f"{build_key}:{deps_key}"
    manifest = JitManifest(
        spec_id=sid,
        spec_json=msgspec.json.encode(spec).decode("utf-8"),
        deps=deps,
        digest=digest,
        so_path=so_path_s,
        binary_sha256=binary_sha,
        exports=exports,
        refusal=refusal,
    )
    mpath = _publish_manifest(Path(out_dir_s), manifest)
    recorder.record_cuda_jit_spec(sid, make_manifest_token(sid, mpath))

    if refusal:
        return module

    kb = KernelBuild(
        name=f"{CUDA_JIT_FAMILY}:{sid}",
        path=so_path_s,
        digest=digest,
        family=CUDA_JIT_FAMILY,
        is_baseline=True,
    )
    binding = _ActiveBinding(module=module, build=kb, manifest=manifest)
    # Do NOT query the CUDA anchor here: parallel_compile() may invoke _on_load_jit
    # on a worker thread whose CUDA current device is not this rank's GPU. Query lazily
    # on the rank main thread inside graph_kernels() keyed by CUDA context!
    with _RUNTIME.lock:
        _RUNTIME.active[sid] = binding
        _RUNTIME.resident[(sid, digest)] = binding
        _RUNTIME.baseline_digests.setdefault(sid, digest)
        proxy = _RUNTIME.proxies.get(sid)
        if proxy is None:
            proxy = _LiveJitModuleProxy(sid)
            _RUNTIME.proxies[sid] = proxy
    return proxy


def install_cuda_jit_provenance_hook() -> bool:
    """Install the idempotent `load_jit` provenance callback without forcing GPU init."""
    if _RUNTIME.hook_installed:
        return True
    try:
        from sglang.kernels.jit.utils.compile import loader as jit_loader
    except Exception:
        return False
    if not hasattr(jit_loader, "set_load_hook"):
        return False
    jit_loader.set_load_hook(_on_load_jit)
    _RUNTIME.hook_installed = True
    return True


def _compile_staged_manifest(
    *,
    manifest_path: Path,
    staged_root: Path,
    live_jit_root: Path,
    artifact_root: Path,
) -> dict[str, Any]:
    """Run inside a clean `CUDA_VISIBLE_DEVICES=""` subprocess to compile one staged spec."""
    from sglang.kernels.jit.utils.compile import (
        cache as jit_cache,
        ninja as jit_ninja,
        paths as jit_paths,
        spec as jit_spec,
    )

    manifest = load_manifest(manifest_path)
    if manifest is None:
        raise RuntimeError(f"Corrupt JitManifest at {manifest_path}")
    if manifest.refusal:
        raise RuntimeError(f"Refused JitManifest {manifest.spec_id}: {manifest.refusal}")

    staged_jit_root = (staged_root / "kernels" / "jit").resolve()
    if not staged_jit_root.is_dir():
        raise RuntimeError(f"Staged kernels/jit directory missing: {staged_jit_root}")

    old_root_s = str(live_jit_root.resolve())
    new_root_s = str(staged_jit_root)

    # Set KERNEL_PATH BEFORE memoized `_anchor_roots()` runs in this subprocess!
    jit_paths.KERNEL_PATH = staged_jit_root
    jit_cache.KERNEL_PATH = staged_jit_root
    jit_spec.KERNEL_PATH = staged_jit_root

    orig_spec = msgspec.json.decode(
        manifest.spec_json.encode("utf-8"), type=jit_spec.BuildSpec
    )
    rebased_spec = msgspec.structs.replace(
        orig_spec,
        cpp_files=tuple(
            _rebase_jit_path(p, old_root_s, new_root_s) for p in orig_spec.cpp_files
        ),
        cuda_files=tuple(
            _rebase_jit_path(p, old_root_s, new_root_s) for p in orig_spec.cuda_files
        ),
        cflags=tuple(
            _rebase_jit_path(f, old_root_s, new_root_s) for f in orig_spec.cflags
        ),
        cuda_cflags=tuple(
            _rebase_jit_path(f, old_root_s, new_root_s) for f in orig_spec.cuda_cflags
        ),
        ldflags=tuple(
            _rebase_jit_path(f, old_root_s, new_root_s) for f in orig_spec.ldflags
        ),
        include_paths=tuple(
            _rebase_jit_path(p, old_root_s, new_root_s)
            for p in orig_spec.include_paths
        ),
        cuda_units=tuple(
            tuple(_rebase_jit_path(d, old_root_s, new_root_s) for d in unit)
            for unit in orig_spec.cuda_units
        ),
    )

    # Guard against any leaked live-tree reference across all fields (incl. exact -L/-I root).
    old_r = old_root_s.rstrip("/")
    for fld in (
        *rebased_spec.cpp_files,
        *rebased_spec.cuda_files,
        *rebased_spec.include_paths,
        *rebased_spec.cflags,
        *rebased_spec.cuda_cflags,
        *rebased_spec.ldflags,
        *(d for unit in rebased_spec.cuda_units for d in unit),
    ):
        if old_r in fld:
            raise RuntimeError(
                f"Unresolved live KERNEL_PATH reference in rebased BuildSpec: {fld!r}"
            )

    # Verify anchor root resolved to the staged tree, never the live tree.
    anchors = dict(jit_cache._anchor_roots())
    if anchors.get("kernels") != staged_jit_root:
        raise RuntimeError(
            f"Staged anchor mismatch: {anchors.get('kernels')} != {staged_jit_root}"
        )

    build_file = jit_ninja.generate(rebased_spec)
    build_key = jit_cache.compute_build_key(rebased_spec, build_file=build_file)
    scope = (
        artifact_root.resolve()
        / rebased_spec.module_name
        / f"build-{build_key}"
    )
    scope.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(scope / ".lock", os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        published = jit_cache.find_prebuilt(
            scope=scope, module_name=rebased_spec.module_name
        )
        if published is None:
            staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=str(scope)))
            try:
                _ = jit_ninja.build(
                    spec=rebased_spec, build_dir=staging, build_file=build_file
                )
                deps = jit_ninja.scan_dependencies(staging)
                published = jit_cache.commit_build(
                    rebased_spec,
                    scope=scope,
                    staging=staging,
                    dependencies=deps,
                )
            finally:
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)
    finally:
        os.close(lock_fd)

    if published is None or not published.is_file():
        raise RuntimeError(
            f"Failed to publish staged CUDA JIT build for {rebased_spec.module_name}"
        )

    new_deps = _read_sgl_deps(published.parent)
    if not new_deps:
        raise RuntimeError(f"Published staged build missing sgl_deps.json: {published}")

    leaf_name = published.parent.name
    deps_key = (
        leaf_name[len("deps-") :] if leaf_name.startswith("deps-") else leaf_name
    )
    binary_sha = _sha256_file(published)
    digest = f"{build_key}:{deps_key}:{binary_sha}"

    new_manifest = JitManifest(
        spec_id=manifest.spec_id,
        spec_json=manifest.spec_json,
        deps=new_deps,
        digest=digest,
        so_path=str(published.resolve()),
        binary_sha256=binary_sha,
        exports=manifest.exports,
        refusal="",
    )
    sidecar = _write_manifest_atomic(_sidecar_manifest_path(published.resolve()), new_manifest)
    return {
        "spec_id": manifest.spec_id,
        "digest": digest,
        "so_path": str(published.resolve()),
        "binary_sha256": binary_sha,
        "manifest_path": str(sidecar.resolve()),
    }


class CudaJitKernelAdapter(KernelAdapter):
    """Hot-builds and atomically swaps SGLang `load_jit` TVM-FFI CUDA modules."""

    family: str = CUDA_JIT_FAMILY

    def __init__(
        self,
        *,
        artifact_root: Optional[Path] = None,
        live_jit_root: Optional[Path] = None,
        module_loader: Optional[Callable[[str], Any]] = None,
        max_live_reloads: int = MAX_LIVE_RELOADS,
        compiler_timeout_s: float = 300.0,
        max_compile_workers: int = 4,
    ) -> None:
        self._artifact_root = (
            Path(artifact_root)
            if artifact_root is not None
            else Path(tempfile.gettempdir()) / f"sglang_lu_cuda_jit_{os.getpid()}"
        )
        self._live_jit_root = live_jit_root
        self._module_loader = module_loader
        self._max_live_reloads = max_live_reloads
        self._compiler_timeout_s = compiler_timeout_s
        self._max_compile_workers = max(1, int(max_compile_workers))
        self._last_op_impls: dict[str, Callable] = {}
        self._last_unused_modules: tuple[int, ...] = ()

    def _resolve_live_jit_root(self) -> Path:
        if self._live_jit_root is not None:
            return self._live_jit_root.resolve()
        from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

        return KERNEL_PATH.resolve()

    def _load_so(self, so_path: str) -> Any:
        if self._module_loader is not None:
            return self._module_loader(so_path)
        from tvm_ffi import load_module

        return load_module(so_path)

    def owns(self, path: str) -> bool:
        return path.startswith(_OWNED_PREFIXES) and path.endswith(_OWNED_SUFFIXES)

    def prepare(
        self,
        *,
        staged_tree: SourceTree,
        changed_paths: Sequence[str],
        active_kernels: Sequence[str],
    ) -> list[KernelBuild]:
        owned = [p for p in changed_paths if self.owns(p)]
        if not owned:
            return []

        complete, token_map = parse_manifest_tokens(active_kernels)
        if not complete or not token_map:
            raise RuntimeError(
                "CudaJitKernelAdapter missing complete rank manifest provenance"
            )

        dep_to_sids: dict[str, set[str]] = defaultdict(set)
        manifests: dict[str, tuple[JitManifest, Path]] = {}
        for sid, mpath in sorted(token_map.items()):
            mf = load_manifest(mpath)
            if mf is None:
                raise RuntimeError(f"Unreadable CUDA JIT manifest: {mpath}")
            manifests[sid] = (mf, mpath)
            for dep_rel, _ in mf.deps:
                dep_to_sids[dep_rel].add(sid)

        affected_sids: set[str] = set()
        for cp in owned:
            sids = dep_to_sids.get(cp)
            if not sids:
                raise RuntimeError(
                    f"Changed CUDA JIT file {cp!r} is not in any active specialization's sgl_deps.json"
                )
            affected_sids.update(sids)

        for sid in sorted(affected_sids):
            mf, _ = manifests[sid]
            if mf.refusal:
                raise RuntimeError(
                    f"Affected CUDA JIT specialization {sid} is ineligible: {mf.refusal}"
                )

        live_jit_root = self._resolve_live_jit_root()
        self._artifact_root.mkdir(parents=True, exist_ok=True)
        st_noexec = getattr(os, "ST_NOEXEC", 0)
        if st_noexec:
            try:
                if os.statvfs(self._artifact_root).f_flag & st_noexec:
                    raise RuntimeError(
                        f"CUDA JIT artifact directory {self._artifact_root} is on a "
                        "noexec filesystem; set TMPDIR to an executable local directory"
                    )
            except OSError:
                pass
        ordered_sids = sorted(affected_sids)
        try:
            avail_cpus = max(1, len(os.sched_getaffinity(0)))
        except (AttributeError, OSError):
            avail_cpus = max(1, os.cpu_count() or 1)
        workers = max(1, min(self._max_compile_workers, avail_cpus, len(ordered_sids)))
        per_child_jobs = max(1, min(4, avail_cpus // workers))
        deadline = time.monotonic() + self._compiler_timeout_s
        cancel_ev = threading.Event()
        procs_lock = threading.Lock()
        active_procs: set[subprocess.Popen[str]] = set()
        staged_root_s = str(Path(staged_tree.root).resolve())
        live_root_s = str(live_jit_root)
        art_root_s = str(self._artifact_root.resolve())

        def _kill_proc_group(p: subprocess.Popen[str]) -> None:
            # Always signal the whole process group even if the leader exited,
            # so nvcc/ninja descendants never orphan or hold stdout/stderr pipes.
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                try:
                    p.kill()
                except OSError:
                    pass

        def _cancel_all() -> None:
            cancel_ev.set()
            with procs_lock:
                procs = list(active_procs)
            for p in procs:
                _kill_proc_group(p)

        def _compile_one(sid: str) -> KernelBuild:
            if cancel_ev.is_set():
                raise RuntimeError(f"CUDA JIT compile cancelled for {sid}")
            _, mpath = manifests[sid]
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["MAX_JOBS"] = str(per_child_jobs)
            cmd = [
                sys.executable,
                "-P",
                "-m",
                "sglang.srt.live_update.cuda_jit_adapter",
                "--manifest",
                str(mpath),
                "--staged-root",
                staged_root_s,
                "--live-jit-root",
                live_root_s,
                "--artifact-root",
                art_root_s,
            ]
            with procs_lock:
                if cancel_ev.is_set():
                    raise RuntimeError(f"CUDA JIT compile cancelled for {sid}")
                if deadline - time.monotonic() <= 0:
                    raise RuntimeError(
                        f"CUDA JIT aside compile timed out for {sid} after {self._compiler_timeout_s}s"
                    )
                child = subprocess.Popen(
                    cmd,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                active_procs.add(child)
            try:
                rem = max(0.0, deadline - time.monotonic())
                out_s, err_s = child.communicate(timeout=rem)
            except subprocess.TimeoutExpired:
                _kill_proc_group(child)
                child.wait()
                raise RuntimeError(
                    f"CUDA JIT aside compile timed out for {sid} after {self._compiler_timeout_s}s"
                )
            except BaseException:
                _kill_proc_group(child)
                child.wait()
                raise
            finally:
                with procs_lock:
                    active_procs.discard(child)

            if cancel_ev.is_set():
                raise RuntimeError(f"CUDA JIT compile cancelled for {sid}")
            if child.returncode != 0:
                tail = (err_s or out_s or "")[-2000:]
                raise RuntimeError(
                    f"CUDA JIT aside compile failed for {sid} (rc={child.returncode}): {tail}"
                )
            result = json.loads(out_s.strip().splitlines()[-1])
            if result.get("spec_id") != sid:
                raise RuntimeError(
                    f"CUDA JIT compiler spec_id mismatch: {result.get('spec_id')!r} != {sid!r}"
                )
            so_p = Path(result["so_path"])
            sc_p = _sidecar_manifest_path(so_p)
            sc_mf = load_manifest(sc_p)
            if (
                sc_mf is None
                or sc_mf.spec_id != sid
                or sc_mf.digest != result["digest"]
                or not sc_mf.deps
                or sc_mf.binary_sha256 != result["binary_sha256"]
                or _sha256_file(so_p) != sc_mf.binary_sha256
            ):
                raise RuntimeError(
                    f"CUDA JIT staged artifact integrity verification failed for {sid}: {so_p}"
                )
            return KernelBuild(
                name=f"{CUDA_JIT_FAMILY}:{sid}",
                path=str(so_p.resolve()),
                digest=result["digest"],
                family=CUDA_JIT_FAMILY,
                is_baseline=False,
            )

        if workers == 1:
            return [_compile_one(sid) for sid in ordered_sids]

        results_by_sid: dict[str, KernelBuild] = {}
        first_err: Optional[BaseException] = None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                futs = {pool.submit(_compile_one, sid): sid for sid in ordered_sids}
                for fut in as_completed(futs):
                    sid = futs[fut]
                    try:
                        results_by_sid[sid] = fut.result()
                    except BaseException as exc:
                        if first_err is None:
                            first_err = exc
                            _cancel_all()
            except BaseException:
                _cancel_all()
                raise
        if first_err is not None:
            raise first_err
        return [results_by_sid[sid] for sid in ordered_sids]

    def activate(self, builds: Sequence[KernelBuild]) -> list[KernelBuild]:
        mine = [b for b in builds if b.family == CUDA_JIT_FAMILY]
        if not mine:
            return []

        with _RUNTIME.lock:
            staged_bindings: dict[str, _ActiveBinding] = {}
            staged_manifest_paths: dict[str, Optional[Path]] = {}
            undo: list[KernelBuild] = []

            # Phase 1: verify sidecar manifest + binary SHA256 BEFORE loading any .so!
            for kb in mine:
                if not kb.name.startswith(f"{CUDA_JIT_FAMILY}:"):
                    raise RuntimeError(f"Malformed CUDA JIT KernelBuild name: {kb.name!r}")
                sid = kb.name[len(f"{CUDA_JIT_FAMILY}:") :]
                prev = _RUNTIME.active.get(sid)
                if prev is None:
                    raise RuntimeError(
                        f"CUDA JIT specialization {sid!r} is not active on this rank"
                    )

                pinned = _RUNTIME.resident.get((sid, kb.digest))
                if pinned is not None:
                    staged_bindings[sid] = pinned
                    sc_p = _sidecar_manifest_path(Path(pinned.manifest.so_path))
                    staged_manifest_paths[sid] = sc_p if sc_p.is_file() else None
                else:
                    if kb.is_baseline:
                        raise RuntimeError(
                            f"Baseline CUDA JIT binding {(sid, kb.digest)!r} not pinned"
                        )
                    if _RUNTIME.extra_loads >= self._max_live_reloads:
                        raise RuntimeError(
                            f"CUDA JIT live reload cap ({self._max_live_reloads}) reached; "
                            "trigger WARM_RESTART to reclaim resident .so libraries"
                        )
                    so_p = Path(kb.path)
                    if not so_p.is_file():
                        raise RuntimeError(f"Missing CUDA JIT .so artifact: {so_p}")

                    sc_p = _sidecar_manifest_path(so_p)
                    sc_mf = load_manifest(sc_p) if sc_p.is_file() else None
                    actual_sha = _sha256_file(so_p)
                    # Unconditionally require a well-formed `bk:dk:<64-hex>` digest and
                    # verify the on-disk binary SHA-256 against it BEFORE dlopen!
                    d_parts = kb.digest.split(":")
                    if (
                        len(d_parts) != 3
                        or not d_parts[0]
                        or not d_parts[1]
                        or len(d_parts[2]) != 64
                        or any(c not in "0123456789abcdef" for c in d_parts[2])
                    ):
                        raise RuntimeError(
                            f"Malformed CUDA JIT KernelBuild.digest (expected bk:dk:<64-hex>): {kb.digest!r}"
                        )
                    if actual_sha != d_parts[2]:
                        raise RuntimeError(
                            f"CUDA JIT binary SHA256 mismatch vs prepared KernelBuild.digest: {so_p}"
                        )
                    if sc_mf is not None:
                        if (
                            sc_mf.spec_id != sid
                            or sc_mf.digest != kb.digest
                            or not sc_mf.deps
                            or actual_sha != sc_mf.binary_sha256
                        ):
                            raise RuntimeError(
                                f"CUDA JIT sidecar manifest/SHA256 mismatch before dlopen: {so_p}"
                            )
                        new_mf = sc_mf
                    elif self._module_loader is None:
                        raise RuntimeError(
                            f"Missing required CUDA JIT sidecar manifest before dlopen: {sc_p}"
                        )
                    else:
                        new_mf = msgspec.structs.replace(
                            prev.manifest,
                            digest=kb.digest,
                            so_path=str(so_p),
                            binary_sha256=actual_sha,
                        )

                    _RUNTIME.extra_loads += 1
                    _RUNTIME.released_keys.discard((sid, kb.digest))
                    new_mod = self._load_so(str(so_p))
                    for exp in prev.manifest.exports:
                        if not hasattr(new_mod, exp):
                            raise RuntimeError(
                                f"Compiled CUDA JIT module {so_p} missing export {exp!r}"
                            )
                    new_binding = _ActiveBinding(
                        module=new_mod, build=kb, manifest=new_mf
                    )
                    _RUNTIME.resident[(sid, kb.digest)] = new_binding
                    staged_bindings[sid] = new_binding
                    staged_manifest_paths[sid] = sc_p if sc_p.is_file() else None

                undo.append(
                    KernelBuild(
                        name=kb.name,
                        path=prev.manifest.so_path,
                        digest=prev.build.digest,
                        family=CUDA_JIT_FAMILY,
                        is_baseline=(
                            prev.build.digest == _RUNTIME.baseline_digests.get(sid)
                        ),
                    )
                )

            # Phase 2: atomic dictionary swap + manifest token replacement + digest cache clear.
            new_active = dict(_RUNTIME.active)
            new_active.update(staged_bindings)
            _RUNTIME.active = new_active

            rec = sys.modules.get("sglang.srt.live_update.recorder")
            if rec is not None and hasattr(rec, "replace_cuda_jit_spec"):
                out_dir_s = rec.get_out_dir() if hasattr(rec, "get_out_dir") else None
                for sid, binding in staged_bindings.items():
                    mp = staged_manifest_paths.get(sid)
                    if mp is None and out_dir_s:
                        mp = _publish_manifest(Path(out_dir_s), binding.manifest)
                    if mp is not None:
                        rec.replace_cuda_jit_spec(sid, make_manifest_token(sid, mp))

            jit_cache = sys.modules.get("sglang.kernels.jit.utils.compile.cache")
            if jit_cache is not None and hasattr(jit_cache, "clear_digest_cache"):
                jit_cache.clear_digest_cache()
            return undo

    def verify(self, builds: Sequence[KernelBuild]) -> None:
        for kb in builds:
            if kb.family != CUDA_JIT_FAMILY:
                continue
            sid = kb.name[len(f"{CUDA_JIT_FAMILY}:") :]
            binding = _RUNTIME.active.get(sid)
            if binding is None or binding.build.digest != kb.digest:
                got = binding.build.digest if binding is not None else "<unbound>"
                raise RuntimeError(
                    f"CUDA JIT specialization {sid!r} digest mismatch: {got!r} != {kb.digest!r}"
                )
            for exp in binding.manifest.exports:
                if not hasattr(binding.module, exp):
                    raise RuntimeError(
                        f"Active CUDA JIT specialization {sid!r} missing export {exp!r}"
                    )

    # ------------------------------------------------------------------
    # PR #57046 CUDA Graph reuse & safe library release integration
    # ------------------------------------------------------------------

    @staticmethod
    def _sid_of(build: KernelBuild) -> Optional[str]:
        pfx = f"{CUDA_JIT_FAMILY}:"
        if build.family != CUDA_JIT_FAMILY or not build.name.startswith(pfx):
            return None
        return build.name[len(pfx) :]

    def snapshot_bindings(self, builds: Sequence[KernelBuild]) -> list[KernelBuild]:
        """Read-only snapshot of currently active bindings for the SIDs in ``builds``."""
        mine = [b for b in builds if b.family == CUDA_JIT_FAMILY]
        if not mine:
            return []
        out: list[KernelBuild] = []
        with _RUNTIME.lock:
            for kb in mine:
                sid = self._sid_of(kb)
                if sid is None or sid not in _RUNTIME.active:
                    raise RuntimeError(
                        f"CUDA JIT specialization {kb.name!r} is not active on this rank"
                    )
                prev = _RUNTIME.active[sid]
                out.append(
                    KernelBuild(
                        name=kb.name,
                        path=prev.manifest.so_path,
                        digest=prev.build.digest,
                        family=CUDA_JIT_FAMILY,
                        is_baseline=(
                            prev.build.digest == _RUNTIME.baseline_digests.get(sid)
                        ),
                    )
                )
        return out

    def stage_bindings(
        self, tx_id: str, builds: Sequence[KernelBuild]
    ) -> list[KernelBuild]:
        """Validate & load candidate ``.so`` builds into resident storage without mutating ``_RUNTIME.active``."""
        mine = [b for b in builds if b.family == CUDA_JIT_FAMILY]
        if not mine:
            return []
        with _RUNTIME.lock:
            staged_map: dict[str, _ActiveBinding] = {}
            for kb in mine:
                sid = self._sid_of(kb)
                if sid is None:
                    raise RuntimeError(f"Malformed CUDA JIT KernelBuild name: {kb.name!r}")
                prev = _RUNTIME.active.get(sid)
                if prev is None:
                    raise RuntimeError(
                        f"CUDA JIT specialization {sid!r} is not active on this rank"
                    )
                pinned = _RUNTIME.resident.get((sid, kb.digest))
                if pinned is not None:
                    staged_map[sid] = pinned
                    continue
                if kb.is_baseline:
                    raise RuntimeError(
                        f"Baseline CUDA JIT binding {(sid, kb.digest)!r} not pinned"
                    )
                if _RUNTIME.extra_loads >= self._max_live_reloads:
                    raise RuntimeError(
                        f"CUDA JIT live reload cap ({self._max_live_reloads}) reached; "
                        "trigger WARM_RESTART to reclaim resident .so libraries"
                    )
                so_p = Path(kb.path)
                if not so_p.is_file():
                    raise RuntimeError(f"Missing CUDA JIT .so artifact: {so_p}")
                sc_p = _sidecar_manifest_path(so_p)
                sc_mf = load_manifest(sc_p) if sc_p.is_file() else None
                actual_sha = _sha256_file(so_p)
                d_parts = kb.digest.split(":")
                if (
                    len(d_parts) != 3
                    or not d_parts[0]
                    or not d_parts[1]
                    or len(d_parts[2]) != 64
                    or any(c not in "0123456789abcdef" for c in d_parts[2])
                ):
                    raise RuntimeError(
                        f"Malformed CUDA JIT KernelBuild.digest (expected bk:dk:<64-hex>): {kb.digest!r}"
                    )
                if actual_sha != d_parts[2]:
                    raise RuntimeError(
                        f"CUDA JIT binary SHA256 mismatch vs prepared KernelBuild.digest: {so_p}"
                    )
                if sc_mf is not None:
                    if (
                        sc_mf.spec_id != sid
                        or sc_mf.digest != kb.digest
                        or not sc_mf.deps
                        or actual_sha != sc_mf.binary_sha256
                    ):
                        raise RuntimeError(
                            f"CUDA JIT sidecar manifest/SHA256 mismatch before dlopen: {so_p}"
                        )
                    new_mf = sc_mf
                elif self._module_loader is None:
                    raise RuntimeError(
                        f"Missing required CUDA JIT sidecar manifest before dlopen: {sc_p}"
                    )
                else:
                    new_mf = msgspec.structs.replace(
                        prev.manifest,
                        digest=kb.digest,
                        so_path=str(so_p),
                        binary_sha256=actual_sha,
                    )
                _RUNTIME.extra_loads += 1
                _RUNTIME.released_keys.discard((sid, kb.digest))
                new_mod = self._load_so(str(so_p))
                for exp in prev.manifest.exports:
                    if not hasattr(new_mod, exp):
                        raise RuntimeError(
                            f"Compiled CUDA JIT module {so_p} missing export {exp!r}"
                        )
                new_binding = _ActiveBinding(module=new_mod, build=kb, manifest=new_mf)
                _RUNTIME.resident[(sid, kb.digest)] = new_binding
                staged_map[sid] = new_binding
            _RUNTIME.staged[tx_id] = staged_map
        return list(mine)

    def discard_staged_bindings(self, tx_id: str) -> None:
        with _RUNTIME.lock:
            _RUNTIME.staged.pop(tx_id, None)
        self._last_op_impls.clear()
        self._last_unused_modules = ()

    def loaded_inventory(self) -> dict[KernelBuild, Optional[int]]:
        """Complete rank-local resident CUDA JIT build inventory for ``GraphStep.finalize``."""
        with _RUNTIME.lock:
            return {
                KernelBuild(
                    name=b.build.name,
                    path=b.manifest.so_path,
                    digest=b.build.digest,
                    family=CUDA_JIT_FAMILY,
                    is_baseline=(
                        b.build.digest == _RUNTIME.baseline_digests.get(sid)
                    ),
                ): None
                for (sid, _), b in _RUNTIME.resident.items()
            }

    def active_builds(self) -> list[KernelBuild]:
        """Currently active CUDA JIT bindings (eager + graph paths)."""
        with _RUNTIME.lock:
            return [
                KernelBuild(
                    name=b.build.name,
                    path=b.manifest.so_path,
                    digest=b.build.digest,
                    family=CUDA_JIT_FAMILY,
                    is_baseline=(
                        b.build.digest == _RUNTIME.baseline_digests.get(sid)
                    ),
                )
                for sid, b in _RUNTIME.active.items()
            ]

    def graph_communication(self, build: KernelBuild):
        from sglang.srt.live_update.cuda_graph.spec import KernelCommunication
        from sglang.srt.live_update.graph_op_policies import (
            classify_cuda_jit_communication,
        )

        sid = self._sid_of(build)
        if sid is None:
            return KernelCommunication.UNKNOWN
        with _RUNTIME.lock:
            binding = _RUNTIME.resident.get((sid, build.digest)) or _RUNTIME.active.get(
                sid
            )
        if binding is None:
            return KernelCommunication.UNKNOWN
        return classify_cuda_jit_communication(binding.manifest)

    def graph_kernels(self, builds: Sequence[KernelBuild]) -> list[Any]:
        """Return loaded ``KernelRef``s per build without launching any kernel."""
        from sglang.srt.live_update.cuda_graph import driver
        from sglang.srt.live_update.cuda_graph.registry import get_registry
        from sglang.srt.live_update.cuda_graph.spec import KernelRef

        ctx_id = _current_cuda_ctx_id()
        refs: list[KernelRef] = []
        seen_funcs: set[int] = set()
        for kb in builds:
            sid = self._sid_of(kb)
            if sid is None:
                continue
            key = (sid, kb.digest)
            ctx_key = (sid, kb.digest, ctx_id)
            with _RUNTIME.lock:
                cached = list(_RUNTIME.module_refs.get(ctx_key, ()))
                binding = _RUNTIME.resident.get(key)
            if not cached and binding is not None:
                cached = _query_module_anchor_refs(binding.module)
                if cached:
                    with _RUNTIME.lock:
                        _RUNTIME.module_refs[ctx_key] = list(cached)
            # Also collect CUfunctions from recorded OpSites if this build is currently active.
            if not cached and driver.available():
                with _RUNTIME.lock:
                    is_active = (
                        sid in _RUNTIME.active
                        and _RUNTIME.active[sid].build.digest == kb.digest
                    )
                if is_active:
                    pfx = f"cuda_jit/{sid}/"
                    found: list[KernelRef] = []
                    seen_mods: set[int] = set()
                    for entry in get_registry().entries():
                        for site in entry.sites:
                            if not site.region_signature and site.op.startswith(pfx):
                                for node in site.nodes:
                                    if driver.is_kernel_node(node):
                                        kn = driver.kernel_node_at(node)
                                        mod_h = driver.func_module(kn.func)
                                        if mod_h not in seen_mods:
                                            seen_mods.add(mod_h)
                                            found.append(
                                                KernelRef(name=kn.name, func=kn.func)
                                            )
                    if found:
                        cached = found
                        with _RUNTIME.lock:
                            _RUNTIME.module_refs[ctx_key] = list(found)
            for ref in cached:
                if ref.func and ref.func not in seen_funcs:
                    seen_funcs.add(ref.func)
                    refs.append(ref)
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
        """Derive and canary-verify ``GraphSwap`` replacements for staged CUDA JIT builds."""
        from sglang.srt.live_update.cuda_graph import driver
        from sglang.srt.live_update.cuda_graph.registry import get_registry
        from sglang.srt.live_update.graph_op_policies import build_cuda_jit_graph_swaps

        self._last_op_impls = {}
        self._last_unused_modules = ()
        if not driver.available() or len(previous) != len(builds):
            return None

        entries = (
            list(active_entries)
            if active_entries is not None
            else get_registry().entries()
        )
        all_swaps: list[Any] = []
        unused_mods: set[int] = set()
        op_impls: dict[str, Callable] = {}

        for old_b, new_b in zip(previous, builds, strict=True):
            sid = self._sid_of(old_b)
            if sid is None or sid != self._sid_of(new_b):
                return None
            with _RUNTIME.lock:
                old_binding = _RUNTIME.resident.get((sid, old_b.digest))
                new_binding = _RUNTIME.resident.get((sid, new_b.digest))
            if old_binding is None or new_binding is None:
                return None
            old_refs = self.graph_kernels([old_b])
            if not old_refs:
                return None
            old_mods = {driver.func_module(r.func) for r in old_refs if r.func}
            if not old_mods:
                return None

            swaps, impls = build_cuda_jit_graph_swaps(
                sid=sid,
                manifest=old_binding.manifest,
                candidate_manifest=new_binding.manifest,
                old_module=old_binding.module,
                new_module=new_binding.module,
                old_modules=old_mods,
                active_entries=entries,
                communication=communication,
            )
            if swaps is None:
                return None
            if not swaps:
                # Verified 0 nodes in active_entries belong to old_mods -> eager-only KEEP.
                unused_mods.update(old_mods)
                continue
            for sw in swaps:
                all_swaps.append(
                    msgspec.structs.replace(
                        sw, source_modules=tuple(sorted(old_mods))
                    )
                )
            op_impls.update(impls)

        self._last_op_impls = op_impls
        self._last_unused_modules = tuple(sorted(unused_mods))
        return all_swaps

    def consume_graph_swap_extras(self) -> tuple[dict[str, Callable], tuple[int, ...]]:
        """Return ``(op_impls, verified_unused_modules)`` produced by the latest ``graph_swaps``."""
        return dict(self._last_op_impls), tuple(self._last_unused_modules)

    @staticmethod
    def _so_is_mapped(so_path: str) -> bool:
        if not so_path:
            return False
        try:
            real = str(Path(so_path).resolve())
            with open("/proc/self/maps", "r", encoding="utf-8", errors="ignore") as f:
                return any(real in line or so_path in line for line in f)
        except OSError:
            return False

    def release(self, builds: Sequence[KernelBuild]) -> list[KernelBuild]:
        """Safely unload unreferenced non-baseline CUDA JIT modules via TVM-FFI ``unload_jit``."""
        import gc

        released: list[KernelBuild] = []
        for kb in builds:
            sid = self._sid_of(kb)
            if sid is None or kb.is_baseline:
                continue
            key = (sid, kb.digest)
            with _RUNTIME.lock:
                cur = _RUNTIME.active.get(sid)
                if cur is not None and cur.build.digest == kb.digest:
                    continue
                if any(
                    sid in sm and sm[sid].build.digest == kb.digest
                    for sm in _RUNTIME.staged.values()
                ):
                    continue
                binding = _RUNTIME.resident.pop(key, None)
                if binding is None:
                    continue
                for rk in [k for k in list(_RUNTIME.module_refs) if k[:2] == key]:
                    _RUNTIME.module_refs.pop(rk, None)

            mod = binding.module
            so_path = binding.manifest.so_path
            del binding
            self._last_op_impls.clear()
            if self._module_loader is None:
                from sglang.kernels.jit.utils.compile.loader import unload_jit

                unload_jit(mod)
            del mod
            gc.collect()

            unmapped = (
                True
                if self._module_loader is not None
                else not self._so_is_mapped(so_path)
            )
            if unmapped:
                with _RUNTIME.lock:
                    if key not in _RUNTIME.released_keys:
                        _RUNTIME.released_keys.add(key)
                        _RUNTIME.extra_loads = max(0, _RUNTIME.extra_loads - 1)
                released.append(kb)
        return released


def _main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile one staged SGLang CUDA JIT BuildSpec without CUDA init."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--staged-root", required=True)
    parser.add_argument("--live-jit-root", required=True)
    parser.add_argument("--artifact-root", required=True)
    args = parser.parse_args(argv)
    out = _compile_staged_manifest(
        manifest_path=Path(args.manifest),
        staged_root=Path(args.staged_root),
        live_jit_root=Path(args.live_jit_root),
        artifact_root=Path(args.artifact_root),
    )
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
