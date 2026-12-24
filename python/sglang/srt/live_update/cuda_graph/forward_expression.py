"""Map allocating Tensor method expressions to one verified CUDA region.

Observe the first receiver and the result at its next use or PY_RETURN.
All other results are private stack temporaries. A replacement may therefore
use the original output as its accumulator, including across a split/fusion.
"""

from __future__ import annotations

import ast
import dis
import inspect
import sys
from collections import Counter

import torch

from sglang.srt.live_update.cuda_graph.forward_region import (
    _BINARY,
    _UNARY,
    _verified_region,
)
from sglang.srt.live_update.cuda_graph.recording import TensorMeta
from sglang.srt.live_update.cuda_graph.region_record import region_signature
from sglang.srt.live_update.cuda_graph.spec import GraphUpdateRefused

_OUT = {
    **_UNARY,
    **_BINARY,
    "square": torch.square,
    "exp": torch.exp,
    "rsqrt": torch.rsqrt,
    "sqrt": torch.sqrt,
    "addcmul": torch.addcmul,
}
_ARITY = {name: 0 for name in _OUT} | dict.fromkeys(_BINARY, 1) | {"addcmul": 2}
_LIMIT = 6
_DISPATCH_DEPTH = getattr(torch._C, "_len_torch_dispatch_stack", None)
_FUNCTION_DEPTH = getattr(torch._C, "_len_torch_function_stack", None)


def _inputs(receiver, ops):
    """Shared grammar for the live bytecode and both untrusted ASTs."""
    if not 1 <= len(ops) <= _LIMIT:
        return ()
    names = [receiver]
    for method, args in ops:
        if _ARITY.get(method) != len(args):
            return ()
        for arg in args:
            if type(arg) is str:
                if arg not in names:
                    names.append(arg)
            elif (
                method not in _BINARY
                or type(arg) not in (float, int)
                or not -65504 <= arg <= 65504
            ):
                return ()
    return tuple(names)


def _name(key, target, inputs):
    return f"sglang.expr:{key}:{target}:{','.join(inputs)}"


def _windows(code):
    """CPython 3.12: never cross a jump, store, nested call or keyword."""
    if (
        not _OUT.keys() & set(code.co_names)
        or code.co_exceptiontable
        or code.co_freevars
        or code.co_cellvars
        or code.co_flags
        & (inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR)
    ):
        return
    ins = list(dis.get_instructions(code))
    if (
        not ins
        or ins[-1].opname != "RETURN_VALUE"
        or any(i.is_jump_target or i.opname.startswith("RETURN") for i in ins[:-1])
    ):
        return
    stores = Counter(i.argval for i in ins if i.opname == "STORE_FAST")
    for i, load in enumerate(ins):
        if load.opname != "LOAD_FAST":
            continue
        j, ops = i + 1, []
        while j < len(ins) and ins[j].opname == "LOAD_ATTR":
            attr = ins[j]
            arity = _ARITY.get(attr.argval)
            if arity is None or not attr.arg & 1 or j + arity + 1 >= len(ins):
                break
            args = ins[j + 1 : j + 1 + arity]
            call = ins[j + 1 + arity]
            if (
                call.opname != "CALL"
                or call.arg != arity
                or any(
                    a.opname != "LOAD_FAST"
                    and not (
                        a.opname == "LOAD_CONST" and type(a.argval) in (int, float)
                    )
                    for a in args
                )
            ):
                break
            if not ops:
                start = call.offset
            ops.append((attr.argval, tuple(a.argval for a in args)))
            j += arity + 2
        inputs = _inputs(load.argval, ops)
        if not inputs or j >= len(ins):
            continue
        target, consumer = "<return>", None
        if ins[j].opname == "STORE_FAST":
            target = ins[j].argval
            if (
                stores[target] != 1
                or j + 2 >= len(ins)
                or ins[j + 1].opname != "LOAD_FAST"
                or ins[j + 1].argval != target
            ):
                continue
            use = ins[j + 2]
            if use.opname == "LOAD_ATTR" and use.arg & 1:
                # Only a direct Tensor consumer. Its CALL precedes its first
                # launch, so no consumer kernel belongs to this region.
                method = getattr(torch.Tensor, use.argval, None)
                k = j + 3
                while k < len(ins) and ins[k].opname in ("LOAD_FAST", "LOAD_CONST"):
                    k += 1
                if method is None or k >= len(ins) or ins[k].opname != "CALL":
                    continue
                consumer = ins[k].offset, method
            elif use.opname != "RETURN_VALUE":
                continue
        elif ins[j].opname != "RETURN_VALUE":
            continue
        yield start, target, inputs, tuple(ops), consumer


def has_expression(code):
    return next(_windows(code), None) is not None


def expression_calls(key, code, handlers, observe):
    """Keep existing gate/link ownership; close a producer before its consumer."""
    from sglang.srt.live_update.cuda_graph.forward import return_op

    reserved = set(handlers)
    for start, target, inputs, ops, consumer in _windows(code):
        if start in reserved:
            continue
        name = _name(key, target, inputs)
        slot = None if consumer else return_op(key)

        def begin(
            fn,
            arg,
            name=name,
            inputs=inputs,
            ops=ops,
            slot=slot,
            previous=handlers.get(start),
        ):
            if previous:
                previous(fn, arg)
            # Both observers call this handler directly from on_call. Read
            # only the named local operands, never a model attribute/global.
            extra = ()
            if len(inputs) > 1:
                frame = sys._getframe(2)
                local = frame.f_locals if frame.f_code is code else {}
                extra = tuple(local.get(n) for n in inputs[1:])
            if (
                not _DISPATCH_DEPTH
                or not _FUNCTION_DEPTH
                or _DISPATCH_DEPTH()
                or _FUNCTION_DEPTH()
            ):
                arg = None
            observe(
                name,
                getattr(torch.Tensor, ops[0][0]),
                len(ops),
                fn,
                arg,
                slot,
                extra=extra,
                evidence=f"{name}:{ops!r}",
            )

        handlers[start] = begin
        if consumer:
            offset, method = consumer

            def end(fn, arg, name=name, method=method, previous=handlers.get(offset)):
                observe(name, method, 0, fn, arg)
                if previous:
                    previous(fn, arg)

            handlers[offset] = end


def _parse(stmt):
    if isinstance(stmt, ast.Return):
        target = "<return>"
    elif (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    ):
        target = stmt.targets[0].id
    else:
        return None
    expr = stmt.value
    ops = []
    while isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        if expr.keywords or len(ops) >= _LIMIT:
            return None
        args = []
        for arg in expr.args:
            if isinstance(arg, ast.Name):
                args.append(arg.id)
                continue
            negative = isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub)
            literal = arg.operand if negative else arg
            if not isinstance(literal, ast.Constant) or type(literal.value) not in (
                int,
                float,
            ):
                return None
            args.append(-literal.value if negative else literal.value)
        ops.append((expr.func.attr, tuple(args)))
        expr = expr.func.value
    ops = tuple(reversed(ops))
    if isinstance(expr, ast.Name) and (inputs := _inputs(expr.id, ops)):
        return target, inputs, ops
    return None


def _launchers(inputs, ops):
    def operands(args, tensors):
        return tuple(tensors[a] if type(a) is str else a for a in args)

    def reference(*args):
        tensors = dict(zip(inputs, args, strict=True))
        value = args[0]
        for name, params in ops:
            value = getattr(torch.Tensor, name)(value, *operands(params, tensors))
        return value

    def launch(*args, out):
        tensors = dict(zip(inputs, args, strict=True))
        (y,) = out
        first, params = ops[0]
        _OUT[first](args[0], *operands(params, tensors), out=y)
        for name, params in ops[1:]:
            getattr(torch.Tensor, name + "_")(y, *operands(params, tensors))

    return reference, launch


def _check_site(site, inputs, ops, owners):
    out = site.kwargs.get("out", ())
    if (
        len(out) != 1
        or set(site.kwargs) != {"out"}
        or len(site.args) != len(inputs)
        or len(site.nodes) != len(ops)
        or any(owners[int(n)] != 1 for n in site.nodes)
        or not all(isinstance(t, TensorMeta) for t in (*site.args, *out))
    ):
        raise GraphUpdateRefused(f"{site.op}: invalid expression boundary")
    (y,) = out
    try:
        if (
            len(y.shape) != 2
            or y.stride != (y.shape[1], 1)
            or min(y.shape) <= 0
            or y.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or any(t.layout_key() != y.layout_key() for t in site.args)
            or region_signature(site.args, out) != site.region_signature
        ):
            raise ValueError("incompatible expression layout")
    except ValueError as exc:
        raise GraphUpdateRefused(f"{site.op}: {exc}") from exc


def _check_capture(entry, parent, changes, adjacent):
    counts = entry.forward_returns
    if counts is None:
        raise GraphUpdateRefused("unobserved forward expressions")
    ordered = [s for s in entry.sites if s.op in changes]
    if [s.op for s in ordered] != list(changes) * counts.get(parent, 0):
        raise GraphUpdateRefused("incomplete or out-of-order forward expressions")
    for prev, site in zip(ordered, ordered[1:]):
        if site.op in adjacent and prev.kwargs.get("out") != site.args[:1]:
            raise GraphUpdateRefused("unmatched forward expression buffers")
    owners = Counter(int(n) for site in entry.sites for n in site.nodes)
    for name, (inputs, ops, _) in changes.items():
        sites = [s for s in ordered if s.op == name]
        # A splice changes the operation sequence but not the original
        # observation or the boundary. Never combine capture generations.
        observed = {k: v for k, v in counts.items() if k.startswith(name + ":")}
        if (
            name in entry.record_errors
            or len({s.replaced for s in sites}) > 1
            or list(observed.values()) != ([len(sites)] if sites else [])
            or (sites and not sites[0].replaced and f"{name}:{ops!r}" not in observed)
        ):
            raise GraphUpdateRefused(f"{name}: incomplete or stale expression")
        for site in sites:
            _check_site(site, inputs, ops, owners)


def expression_swaps(key, before, after, old_fn, new_fn, entries, parent):
    """Match by unique output and ordered inputs, never by kernel count alone."""
    if len(old_fn.body) != len(new_fn.body):
        return []
    changes, adjacent, targets = {}, set(), set()
    previous = None
    for i, (left, right) in enumerate(zip(old_fn.body, new_fn.body)):
        if ast.dump(left) == ast.dump(right):
            continue
        old, new = _parse(left), _parse(right)
        if not old or not new or old[:2] != new[:2]:
            return []
        target, inputs, ops = old
        name = _name(key, target, inputs)
        if name in changes:
            raise GraphUpdateRefused("ambiguous expression output")
        if previous == (i - 1, inputs[0]):
            adjacent.add(name)
        previous = i, target
        targets.add(target)
        changes[name] = inputs, ops, new[2]
    if not changes or not any(
        any(s.op in changes for s in getattr(entry, "sites", ())) for entry in entries
    ):
        return []  # The original gate/unary paths may own these calls.
    body = new_fn.body
    try:
        new_fn.body = old_fn.body
        if ast.dump(before) != ast.dump(after):
            raise GraphUpdateRefused("edit outside forward expressions")
    finally:
        new_fn.body = body
    writes = Counter(
        n.id
        for n in ast.walk(old_fn)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    )
    if (
        any(writes[target] > 1 for target in targets)
        or sum(isinstance(n, ast.Return) for n in ast.walk(old_fn)) != 1
    ):
        raise GraphUpdateRefused("ambiguous expression assignment")

    for entry in entries:
        _check_capture(entry, parent, changes, adjacent)
    return [
        _verified_region(
            key,
            parent,
            entries,
            name,
            len(inputs),
            old,
            new,
            launchers=_launchers(inputs, new),
        )
        for name, (inputs, old, new) in changes.items()
    ]
