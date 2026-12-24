"""Capture-local, library-independent dense operator boundaries.

Only enroll trusted, deterministic local Python launchers. This is a contract,
not a way to infer hidden writes, communication or index domains from a pointer.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from functools import partial
from types import FunctionType
from typing import Callable

import torch

from sglang.srt.live_update.cuda_graph import driver, native
from sglang.srt.live_update.cuda_graph.recording import OpSite, TensorMeta, _Unfreezable
from sglang.srt.live_update.cuda_graph.region_record import (
    _frozen_region_site,
    _region_tensors,
)
from sglang.srt.live_update.cuda_graph.spec import GraphUpdateRefused


@dataclass(frozen=True)
class Operator:
    """One positional Python boundary. None means one fresh returned tensor.

    An output index instead declares an allocation-free, single-launch stage
    returning None. The output must be fully overwritten. Other arguments are
    immutable, dense floating tensors or literal launch parameters.
    """

    key: str
    fn: FunctionType
    output: int | None = None
    plain_tensors: bool = False

    def __post_init__(self):
        if not isinstance(self.fn, FunctionType) or not self.key:
            raise ValueError("expected a named Python launcher")
        code = self.fn.__code__
        unsupported = (
            inspect.CO_VARARGS
            | inspect.CO_VARKEYWORDS
            | inspect.CO_GENERATOR
            | inspect.CO_COROUTINE
            | inspect.CO_ASYNC_GENERATOR
        )
        if (
            code.co_kwonlyargcount
            or code.co_flags & unsupported
            or not code.co_argcount
        ):
            raise ValueError("expected a synchronous positional operator")
        if self.output is not None and (
            type(self.output) is not int or not 0 <= self.output < code.co_argcount
        ):
            raise ValueError("invalid output index")

    @classmethod
    def from_function(cls, fn, *, output=None, plain_tensors=False):
        """Use the same package-relative keys as the source planner."""
        package = fn.__module__.removeprefix("sglang.").replace(".", "/")
        return cls(f"{package}.py::{fn.__qualname__}", fn, output, plain_tensors)

    def observation(self):
        return self.fn, self.fn.__code__, self.output, self.plain_tensors


_EMPTY_CELL = object()


def _cell_value(cell):
    try:
        return cell.cell_contents
    except ValueError:
        return _EMPTY_CELL


@dataclass(frozen=True)
class TensorRegion(Operator):
    """Trusted local tensor ABI; inputs may be indices, outputs a flat tuple.

    This only records a boundary. The provider must supply domain-valid
    canaries, never uniform random values for arbitrary indices or masks.
    """

    prefix: tuple = ()

    @classmethod
    def bind(cls, key, fn):
        """Observe a positional partial's underlying code without wrapping it."""
        if type(fn) is partial:
            if fn.keywords:
                raise ValueError("unsupported region keyword binding")
            return cls(key, fn.func, prefix=fn.args)
        return cls(key, fn)

    def __post_init__(self):
        if (
            not isinstance(self.fn, FunctionType)
            or not self.key
            or self.output is not None
        ):
            raise ValueError("expected a named tensor region")
        code = self.fn.__code__
        if (
            code.co_kwonlyargcount != len(self.fn.__kwdefaults__ or {})
            or len(self.prefix) > code.co_argcount
            or code.co_flags
            & (
                inspect.CO_VARKEYWORDS
                | inspect.CO_GENERATOR
                | inspect.CO_COROUTINE
                | inspect.CO_ASYNC_GENERATOR
            )
            or not (code.co_argcount or code.co_flags & inspect.CO_VARARGS)
        ):
            raise ValueError("expected a positional tensor region")

    def bindings(self):
        values = dict(
            zip(
                self.fn.__code__.co_freevars,
                map(_cell_value, self.fn.__closure__ or ()),
                strict=True,
            )
        )
        values.update(zip(self.fn.__code__.co_varnames, self.prefix))
        defaults = self.fn.__defaults__ or ()
        end = self.fn.__code__.co_argcount
        for i, v in enumerate(defaults, end - len(defaults)):
            # Optional positional tensors often default to None but the caller
            # supplies them. They must be recorded, never dropped as constants.
            if i >= len(self.prefix) and type(v) in (bool, int, float):
                values[self.fn.__code__.co_varnames[i]] = v
        values.update(self.fn.__kwdefaults__ or {})
        if any(isinstance(v, torch.Tensor) for v in values.values()):
            raise ValueError("pass tensor captures as explicit region arguments")
        return values

    def observation(self):
        return (*super().observation(), self.bindings())

    def inputs(self, local, names, bindings):
        if any(local.get(k, _EMPTY_CELL) is not v for k, v in bindings.items()):
            raise GraphUpdateRefused("ambiguous region closure or static arguments")
        args = tuple(local[n] for n in names if n not in bindings)
        code = self.fn.__code__
        if code.co_flags & inspect.CO_VARARGS:
            args += local[code.co_varnames[code.co_argcount + code.co_kwonlyargcount]]
        return args


def dense_layout(values, output):
    """Return a pointer-free specialization key. Never read graph storage."""
    layout, spans, devices = [], [], set()
    for value in values:
        if not isinstance(value, TensorMeta):
            if (
                output is None
                or (value is not None and type(value) not in (int, bool, float, str))
                or (type(value) is float and not math.isfinite(value))
            ):
                raise GraphUpdateRefused("unsupported operator parameter")
            layout.append((type(value), repr(value)))
            continue
        if value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise GraphUpdateRefused("operator requires dense floating tensors")
        size = 1
        for n, stride in zip(
            reversed(value.shape), reversed(value.stride), strict=True
        ):
            if n <= 0 or stride != size:
                raise GraphUpdateRefused("noncanonical dense layout")
            size *= n
        start, end = value.ptr, value.ptr + size * value.dtype.itemsize
        if not start or start % 16 or any(start < hi and end > lo for lo, hi in spans):
            raise GraphUpdateRefused("unaligned or aliased operator storage")
        devices.add(value.device_index)
        spans.append((start, end))
        layout.append(value.layout_key())
    if len(devices) != 1 or len(spans) < 2:
        raise GraphUpdateRefused("expected input and output on one device")
    if output is not None and (
        output >= len(values) or not isinstance(values[output], TensorMeta)
    ):
        raise GraphUpdateRefused("missing stage output")
    return tuple(layout)


def _snapshot(value):
    """Flat positional ABI only. Never retain a tensor, storage or frame."""
    if not isinstance(value, torch.Tensor):
        if value is None or type(value) in (int, bool, float, str):
            return value
        raise ValueError("unsupported operator parameter")
    # dense_layout checks the exact strides (stricter than is_contiguous)
    # on the immutable snapshot before a site can be used.
    if (
        not value.is_cuda
        or value.layout != torch.strided
        or value.is_conj()
        or value.is_neg()
        or value.storage_offset()
    ):
        raise ValueError("unsupported tensor view")
    return (
        value.data_ptr(),
        value.shape,
        value.stride(),
        value.dtype,
        value.get_device(),
    )


def _meta(value):
    ptr, shape, stride, dtype, device = value
    return TensorMeta(ptr, tuple(shape), stride, dtype, device)


@dataclass(slots=True)
class OperatorCall:
    """Non-owning capture record. Only the two stream frontiers need cloning."""

    op: Operator
    prior: tuple
    args: tuple
    last: object = None
    count: int = 0
    result: tuple | None = None
    probe: object = None

    def chain(self, incoming):
        # Node enumeration order isn't a CUDA guarantee. Walk back exactly
        # the observed count, and prove we reached the original frontier.
        nodes = [driver.cu.CUgraphNode(self.last) if self.probe else self.last]
        for _ in range(self.count - 1):
            parents = incoming.get(int(nodes[-1]), ())
            if len(parents) != 1:
                raise ValueError("ambiguous operator chain")
            nodes.append(parents[0])
        if self.count > 1 and sorted(
            map(int, incoming.get(int(nodes[-1]), ()))
        ) != sorted(map(int, self.prior)):
            raise ValueError("operator frontier changed")
        return tuple(reversed(nodes))

    def site(self, nodes):
        if isinstance(self.op, TensorRegion):
            return _frozen_region_site(self.op.key, nodes, self.args, self.result)
        if any(driver.node_kind(n) != "kernel" for n in nodes):
            raise ValueError("not a local kernel chain")
        args = tuple(_meta(a) if type(a) is tuple else a for a in self.args)
        if self.op.output is None:
            out = _meta(self.result)
            dense_layout((*args, out), None)
            return _frozen_region_site(self.op.key, nodes, args, (out,))
        dense_layout(args, self.op.output)
        return OpSite(self.op.key, nodes, args, {})


def resolve_calls(graph, calls, errors):
    """One edge snapshot for all multi-launch regions, including side edges."""
    incoming, incident = {}, None
    if any(c.count > 1 for c in calls):
        incident = {}
        for edge in driver.edges(graph):
            src, dst, _ = edge
            incoming.setdefault(int(dst), []).append(src)
            incident.setdefault(int(src), []).append(edge)
            incident.setdefault(int(dst), []).append(edge)
    sites = []
    for call in calls:
        try:
            sites.append(call.site(call.chain(incoming)))
        except (GraphUpdateRefused, ValueError) as exc:
            errors[call.op.key] = str(exc)
    return sites, incident


def _boundary(stream):
    """The immediate predecessor(s) of the next launch on this stream."""
    cu = driver.cu
    status, _, graph, deps, _, count = driver.ok(
        cu.cuStreamGetCaptureInfo(cu.CUstream(stream)), "cuStreamGetCaptureInfo"
    )
    if int(status) != int(cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE):
        return None
    return int(graph), driver.node_count(graph), tuple(deps[:count]) if count else ()


_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_device = getattr(torch._C, "_cuda_getDevice", None)


def _stream():
    return torch.cuda.current_stream().cuda_stream


@dataclass(slots=True)
class OperatorHooks:
    codes: tuple
    keys: dict
    begin: Callable
    finish: Callable
    clear: Callable
    probe: object


def operator_hooks(registry, operators):
    """Callbacks for the capture's existing PY_START/PY_RETURN observer."""
    # Code hashing walks bytecode and constants. Keep the original codes alive
    # in keys and use identity. The serving path normally enrolls one launcher.
    if len(operators) == 1:
        (op,) = operators
        code = op.fn.__code__
        codes = (code,)
        keys = {op.key: op.observation()}
        single = op, code.co_varnames[: code.co_argcount]
    else:
        single = None
        keys, selected = {}, {}
        for op in operators:
            code = op.fn.__code__
            keys[op.key] = op.observation()
            selected[id(code)] = op, code.co_varnames[: code.co_argcount]
        if len(selected) != len(operators) or len(keys) != len(operators):
            raise ValueError("ambiguous operator registration")
        codes = tuple(binding[1] for binding in keys.values())
    probe = native.load_boundary()
    boundary = probe.boundary if probe else _boundary
    get_stream = _raw_stream if _device and probe else None
    pending = {}
    observing = registry.observing_operators
    recording = registry.recording

    def start(code, frame):
        if not observing():
            return
        stream = get_stream(_device()) if get_stream else _stream()
        info = boundary(stream)
        if info is None:
            return
        raw, count, frontier = info
        op, names = single or selected[id(code)]
        calls = recording(raw).calls
        try:
            if (
                code is not op.fn.__code__
                or frame.f_globals is not op.fn.__globals__
                or (code.co_freevars and not isinstance(op, TensorRegion))
            ):
                raise GraphUpdateRefused("unbound operator globals or closure")
            local = frame.f_locals
            if op.plain_tensors and any(
                type(local[n]) is not torch.Tensor for n in names
            ):
                raise GraphUpdateRefused("custom tensor dispatch is not supported")
            if isinstance(op, TensorRegion):
                args = op.inputs(local, names, keys[op.key][4])
                frozen = _region_tensors(args)
            elif len(names) == 1:
                value = local[names[0]]
                args = (value,)
                frozen = (_snapshot(value),)
            else:
                args = tuple(map(local.__getitem__, names))
                frozen = tuple(map(_snapshot, args))
            call = OperatorCall(op, frontier, frozen)
            call.probe = probe
            calls.append(call)
            pending[id(frame)] = raw, stream, count, args, call
        except (GraphUpdateRefused, ValueError, KeyError, _Unfreezable) as exc:
            registry.reject_operator(raw, op.key, str(exc) or "unsupported operator")

    def finish(frame, result):
        record = pending.pop(id(frame), None)
        if record is None:
            return
        raw, stream, before, args, call = record
        op = call.op
        try:
            info = boundary(stream)
            if (
                (get_stream(_device()) if get_stream else _stream()) != stream
                or info is None
                or info[0] != raw
            ):
                raise GraphUpdateRefused("capture or operator layout changed")
            if isinstance(op, TensorRegion):
                unchanged = _region_tensors(args) == call.args
            elif len(args) == 1:
                unchanged = _snapshot(args[0]) == call.args[0]
            else:
                unchanged = tuple(map(_snapshot, args)) == call.args
            if not unchanged:
                raise GraphUpdateRefused("capture or operator layout changed")
            count = info[1] - before
            frontier = info[2]
            if (
                count < 1
                or len(frontier) != 1
                or (call.prior and int(frontier[0]) in map(int, call.prior))
            ):
                raise GraphUpdateRefused("expected a new stream-local launch")
            if isinstance(op, TensorRegion):
                outputs = result if isinstance(result, tuple) else (result,)
                call.result = _region_tensors(outputs)
            elif op.output is None:
                if op.plain_tensors and type(result) is not torch.Tensor:
                    raise ValueError("custom tensor result")
                if not isinstance(result, torch.Tensor):
                    raise ValueError("expected a single tensor result")
                call.result = _snapshot(result)
            elif result is not None or count != 1:
                raise ValueError("expected a single output-buffer launch")
            call.count = count
            call.last = frontier[0]
        except (GraphUpdateRefused, ValueError, _Unfreezable) as exc:
            registry.reject_operator(raw, op.key, str(exc) or "unsupported result")

    return OperatorHooks(codes, keys, start, finish, pending.clear, probe)
