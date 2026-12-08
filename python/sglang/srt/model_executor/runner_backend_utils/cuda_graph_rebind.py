"""Rebind one kernel in every captured CUDA graph without recapturing.

Enabled by SGLANG_ENABLE_CUDA_GRAPH_REBIND=1. While graphs are captured, a torch capture-end hook clones each live
template (the default keep_graph=False destroys it right after instantiation). A rebind edits the matching kernel
nodes of the clones and pushes each clone into its executable with cuGraphExecUpdate, which pairs nodes by order,
so the executables SGLang replays are updated in place: no new instantiation, no Python forward.
Run rebind/rollback between two forwards on the thread that launches graphs (the scheduler RPC path does this).
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import importlib
import logging
import time
import weakref
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

try:
    from cuda.bindings import driver as cu
except ImportError:  # pragma: no cover
    cu = None

_SUCCESS = 0


def _ok(ret, what=""):
    err = ret[0]
    if int(err) != _SUCCESS:
        raise RuntimeError(f"{what}: {cu.cuGetErrorName(err)[1]}")
    return None if len(ret) == 1 else ret[1] if len(ret) == 2 else ret[1:]


@functools.lru_cache(maxsize=None)
def _func_name(func: int) -> str:
    return _ok(cu.cuFuncGetName(cu.CUfunction(func)), "cuFuncGetName").decode()


@functools.lru_cache(maxsize=None)
def _param_layout(func: int) -> tuple:
    out, i = [], 0
    while True:
        r = cu.cuFuncGetParamInfo(cu.CUfunction(func), i)
        if int(r[0]) != _SUCCESS:
            return tuple(out)
        out.append((int(r[1]), int(r[2])))
        i += 1


def _attr(func: int, name: str) -> int:
    a = getattr(cu.CUfunction_attribute, "CU_FUNC_ATTRIBUTE_" + name)
    return int(_ok(cu.cuFuncGetAttribute(a, cu.CUfunction(func)), "cuFuncGetAttribute"))


@dataclass
class KernelNode:
    node: object
    params: object  # CUDA_KERNEL_NODE_PARAMS read from the template

    @property
    def func(self) -> int:
        return int(self.params.func)

    @property
    def name(self) -> str:
        return _func_name(self.func)


def kernel_nodes(graph) -> list[KernelNode]:
    n = _ok(cu.cuGraphGetNodes(graph, 0))[1]
    nodes = list(_ok(cu.cuGraphGetNodes(graph, n))[0]) if n else []
    kernel = cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
    return [
        KernelNode(x, _ok(cu.cuGraphKernelNodeGetParams(x)))
        for x in nodes
        if _ok(cu.cuGraphNodeGetType(x)) == kernel
    ]


class _UpdateResultInfo(ctypes.Structure):
    _fields_ = [
        ("result", ctypes.c_int),
        ("errorNode", ctypes.c_void_p),
        ("errorFromNode", ctypes.c_void_p),
    ]


@functools.lru_cache(maxsize=None)
def _exec_update_fn():
    fn = ctypes.CDLL("libcuda.so.1").cuGraphExecUpdate_v2
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_UpdateResultInfo)]
    fn.restype = ctypes.c_int
    return fn


def exec_update(graph_exec: int, template) -> tuple[bool, str]:
    """cuGraphExecUpdate through ctypes so the result code survives a failure. Success needs both the CUresult and
    the update result."""
    info = _UpdateResultInfo(result=-1)
    err = _exec_update_fn()(int(graph_exec), int(template), ctypes.byref(info))
    name = (
        cu.CUgraphExecUpdateResult(info.result).name
        if info.result >= 0
        else f"result {info.result}"
    )
    return err == _SUCCESS and info.result == 0, name


class _Args:
    """A kernelParams array that owns its argument bytes (node-returned pointers die on the next SetParams)."""

    def __init__(self, raw: bytes, layout: tuple):
        self._bufs = [ctypes.create_string_buffer(raw[o : o + s], s) for o, s in layout]
        self._ptrs = (ctypes.c_void_p * len(self._bufs))(
            *[ctypes.addressof(b) for b in self._bufs]
        )

    @property
    def address(self) -> int:
        return ctypes.addressof(self._ptrs)


def _arg_bytes(k: KernelNode) -> bytes:
    layout = _param_layout(k.func)
    kp = int(k.params.kernelParams)
    if not kp or not layout:
        raise ValueError(f"{k.name}: only kernelParams-form nodes are supported")
    buf = bytearray(layout[-1][0] + layout[-1][1])
    ptrs = (ctypes.c_void_p * len(layout)).from_address(kp)
    for i, (off, size) in enumerate(layout):
        buf[off : off + size] = ctypes.string_at(ptrs[i], size)
    return bytes(buf)


def _record(src, func: Optional[int] = None, args: Optional[_Args] = None):
    p = cu.CUDA_KERNEL_NODE_PARAMS()
    p.func = cu.CUfunction(func if func is not None else int(src.func))
    p.gridDimX, p.gridDimY, p.gridDimZ = src.gridDimX, src.gridDimY, src.gridDimZ
    p.blockDimX, p.blockDimY, p.blockDimZ = src.blockDimX, src.blockDimY, src.blockDimZ
    p.sharedMemBytes = src.sharedMemBytes
    p.kernelParams = args.address if args is not None else int(src.kernelParams)
    p.extra = 0
    return p


@dataclass(frozen=True)
class KernelRef:
    name: str
    func: int

    @staticmethod
    def of(func: int) -> KernelRef:
        return KernelRef(_func_name(int(func)), int(func))


@dataclass
class GateReport:
    ok: bool
    reasons: list[str] = field(default_factory=list)


def check_swap(
    old: KernelRef, new: KernelRef, nodes: list[KernelNode], *, pdl_safe: bool
) -> GateReport:
    """Necessary conditions for a function-only swap. They cannot see a changed host launcher or argument meaning."""
    reasons = []
    if _param_layout(old.func) != _param_layout(new.func):
        reasons.append(
            f"parameter layout {_param_layout(old.func)} -> {_param_layout(new.func)}"
        )
    dims = ("WIDTH", "HEIGHT", "DEPTH")
    if [_attr(old.func, f"REQUIRED_CLUSTER_{d}") for d in dims] != [
        _attr(new.func, f"REQUIRED_CLUSTER_{d}") for d in dims
    ]:
        reasons.append("compile-time cluster shape differs")
    need = max((int(k.params.sharedMemBytes) for k in nodes), default=0)
    if need > _attr(new.func, "MAX_DYNAMIC_SHARED_SIZE_BYTES"):
        reasons.append(f"nodes request {need} B dynamic shared memory")
    if not pdl_safe:
        reasons.append(
            "target nodes have PDL in-edges; the new kernel must wait (griddepcontrol.wait)"
        )
    return GateReport(not reasons, reasons)


@dataclass
class _Entry:
    graph: weakref.ref[torch.cuda.CUDAGraph]
    template: object  # our clone of the template the exec was instantiated from
    tag: str


@dataclass
class Receipt:
    graphs: int
    nodes: int
    scan_ms: float
    apply_ms: float
    failures: list[str]
    undo: list = field(default_factory=list, repr=False)
    keep: list = field(default_factory=list, repr=False)

    def summary(self) -> dict:
        return dict(
            graphs=self.graphs,
            nodes=self.nodes,
            scan_ms=round(self.scan_ms, 1),
            apply_ms=round(self.apply_ms, 1),
            failures=self.failures,
        )


class GraphRegistry:
    def __init__(self):
        self._entries: list[_Entry] = []
        self._tag: Optional[str] = None
        self._hook = torch.cuda.graphs.register_graph_capture_end_hook(
            self._on_capture_end
        )

    @contextlib.contextmanager
    def registering(self, tag: str):
        prev, self._tag = self._tag, tag
        try:
            yield self
        finally:
            self._tag = prev

    def _on_capture_end(self, g) -> None:
        if self._tag is None:
            return
        live = cu.CUgraph(
            g.raw_cuda_graph()
        )  # alive inside the hook in both keep_graph modes
        self._entries.append(
            _Entry(
                weakref.ref(g), _ok(cu.cuGraphClone(live), "cuGraphClone"), self._tag
            )
        )

    def entries(self) -> list[_Entry]:
        alive = []
        for e in self._entries:
            if e.graph() is None:
                _ok(cu.cuGraphDestroy(e.template))
            else:
                alive.append(e)
        self._entries = alive
        return alive

    def rebind(
        self,
        old: KernelRef,
        new: KernelRef,
        *,
        require_pdl_safe: bool = True,
        rewrite: Optional[Callable] = None,
    ) -> Receipt:
        t0 = time.perf_counter()
        hits, prog = [], 0
        for e in self.entries():
            ks = [
                k
                for k in kernel_nodes(e.template)
                if k.func == old.func or k.name == old.name
            ]
            if ks:
                hits.append((e, ks))
                prog += _programmatic_in_edges(e.template, ks)
        scan_ms = (time.perf_counter() - t0) * 1e3
        gate = check_swap(
            old,
            new,
            [k for _, ks in hits for k in ks],
            pdl_safe=prog == 0 or not require_pdl_safe,
        )
        if not gate.ok:
            raise ValueError("rebind refused: " + "; ".join(gate.reasons))
        t1, undo, keep, failures = time.perf_counter(), [], [], []
        for e, ks in hits:
            old_recs = []
            for k in ks:
                args = _Args(_arg_bytes(k), _param_layout(k.func))
                keep.append(args)
                old_recs.append((k, _record(k.params, args=args)))
            try:
                for k in ks:
                    _ok(
                        cu.cuGraphKernelNodeSetParams(
                            k.node,
                            rewrite(k) if rewrite else _record(k.params, func=new.func),
                        ),
                        "set",
                    )
                ok, why = exec_update(e.graph().raw_cuda_graph_exec(), e.template)
            except Exception as ex:  # noqa: BLE001
                ok, why = False, str(ex)
            if (
                not ok
            ):  # the exec is unchanged on a rejected update; restore the template too
                for k, p in old_recs:
                    _ok(cu.cuGraphKernelNodeSetParams(k.node, p), "restore")
                failures.append(f"{e.tag}: {why}")
                continue
            undo.append((e, old_recs))
        for e, ks in hits:
            for k in ks:
                k.params = _ok(cu.cuGraphKernelNodeGetParams(k.node))
        r = Receipt(
            len(undo),
            sum(len(o) for _, o in undo),
            scan_ms,
            (time.perf_counter() - t1) * 1e3,
            failures,
            undo,
            keep,
        )
        logger.info("CUDA graph rebind %s -> %s: %s", old.name, new.name, r.summary())
        return r

    def rollback(self, receipt: Receipt) -> None:
        for e, old_recs in receipt.undo:
            for k, p in old_recs:
                _ok(cu.cuGraphKernelNodeSetParams(k.node, p), "rollback")
            ok, why = exec_update(e.graph().raw_cuda_graph_exec(), e.template)
            if not ok:
                raise RuntimeError(f"rollback of {e.tag} failed: {why}")


def _programmatic_in_edges(graph, ks: list[KernelNode]) -> int:
    n = _ok(cu.cuGraphGetEdges(graph, 0))[-1]
    if not n:
        return 0
    _frm, to, data, _ = _ok(cu.cuGraphGetEdges(graph, n))
    targets = {int(k.node) for k in ks}
    return sum(1 for t, d in zip(to, data) if int(t) in targets and int(d.type) != 0)


def harvest(launch: Callable[[], None]) -> list[KernelNode]:
    """Run `launch` eagerly, then inside a throwaway capture, and return the kernel nodes it records."""
    launch()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(g):
        launch()
    nodes = kernel_nodes(cu.CUgraph(g.raw_cuda_graph()))
    _HARVESTED.append(g)  # keep the nodes' parameter storage alive
    return nodes


_HARVESTED: list = []
_REGISTRY: Optional[GraphRegistry] = None


def enabled() -> bool:
    return bool(envs.SGLANG_ENABLE_CUDA_GRAPH_REBIND.get()) and cu is not None


def get_registry() -> GraphRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = GraphRegistry()
    return _REGISTRY


def registered(tag: str):
    """Decorator for capture functions: register every graph they capture when rebind is enabled."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not enabled():
                return fn(*args, **kwargs)
            with get_registry().registering(tag):
                return fn(*args, **kwargs)

        return wrapper

    return deco


def _resolve(symbol: str):
    module, attr = symbol.split(":")
    return importlib.import_module(module), attr


_STACK: list = []  # (receipt, call_site, previous callable)


def rebind_python_op(params: dict) -> dict:
    """Scheduler RPC body. params: old, new = 'module:function' launching one kernel each with (input, out);
    call_site = 'module:attr' the model calls; sample_shape = [rows, 2 * hidden] of a representative input."""
    if not enabled():
        raise RuntimeError("set SGLANG_ENABLE_CUDA_GRAPH_REBIND=1 before startup")
    rows, two_h = params.get("sample_shape", [8, 2 * 4096])
    x = torch.randn(
        rows,
        two_h,
        device="cuda",
        dtype=getattr(torch, params.get("dtype", "bfloat16")),
    )
    o = torch.empty(rows, two_h // 2, device="cuda", dtype=x.dtype)
    refs = []
    for sym in (params["old"], params["new"]):
        m, a = _resolve(sym)
        fn = getattr(m, a)
        ks = harvest(lambda: fn(x, o))
        if len(ks) != 1:
            raise ValueError(
                f"{sym} launched {len(ks)} kernels; a function swap needs exactly one"
            )
        refs.append(KernelRef.of(ks[0].func))
    receipt = get_registry().rebind(
        refs[0], refs[1], require_pdl_safe=not params.get("assume_pdl_safe", False)
    )
    site_m, site_a = _resolve(params["call_site"])
    new_m, new_a = _resolve(params["new"])
    _STACK.append((receipt, (site_m, site_a), getattr(site_m, site_a)))
    setattr(
        site_m, site_a, getattr(new_m, new_a)
    )  # eager calls and later captures run the new code too
    return dict(receipt.summary(), old=refs[0].name, new=refs[1].name)


def rollback_last() -> dict:
    receipt, (site_m, site_a), prev = _STACK.pop()
    get_registry().rollback(receipt)
    setattr(site_m, site_a, prev)
    return receipt.summary()
