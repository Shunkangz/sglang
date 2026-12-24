"""Bounded, straight-line tensor expressions with one private accumulator."""

from __future__ import annotations

import ast
import dis
import math
from dataclasses import dataclass

import torch

_UNARY = frozenset({"abs", "neg", "sigmoid", "tanh", "square", "exp", "sin", "cos"})
_BINARY = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul"}
_METHODS = _UNARY.union(_BINARY.values())
_LIMIT = 8


def possible_launcher(code):
    """Cheap capture-time filter only. Authorization uses the entire source pair."""
    if (
        not 1 <= code.co_argcount <= _LIMIT
        or code.co_freevars
        or code.co_kwonlyargcount
        or not _METHODS.issuperset(code.co_names)
        or len(code.co_code) > 512
    ):
        return False
    if code.co_names:
        return True
    return any(
        op.opname == "UNARY_NEGATIVE"
        or (op.opname == "BINARY_OP" and op.argrepr in ("+", "-", "*"))
        for op in dis.get_instructions(code)
    )


@dataclass(frozen=True)
class Pointwise:
    first: int
    # A right operand is either another input slot or a literal, never an
    # intermediate that has already been overwritten by the next launch.
    steps: tuple[tuple[str, int | None, int | float | None], ...]

    def launch(self, *inputs, out):
        (dst,) = out
        lhs = inputs[self.first]
        for name, index, literal in self.steps:
            op = getattr(torch, name)
            rhs = literal if index is None else inputs[index]
            if rhs is None:
                op(lhs, out=dst)
            else:
                op(lhs, rhs, out=dst)
            lhs = dst


def expression(fn):
    """Accept only a single-use assignment chain, ending in a fresh tensor."""
    args = fn.args
    if (
        fn.decorator_list
        or args.defaults
        or args.kwonlyargs
        or args.vararg
        or args.kwarg
        or not 1 <= len(fn.body) <= _LIMIT + 1
        or not isinstance(fn.body[-1], ast.Return)
    ):
        return None
    slots = {a.arg: i for i, a in enumerate((*args.posonlyargs, *args.args))}
    if not 1 <= len(slots) <= _LIMIT:
        return None
    first = None
    pending = None
    steps = []
    for stmt in fn.body:
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                return None
            target = stmt.targets[0].id
            if target in slots:
                return None
        elif isinstance(stmt, ast.Return):
            target = None
        else:
            return None
        node = stmt.value
        reversed_steps = []
        while not isinstance(node, ast.Name):
            if len(steps) + len(reversed_steps) >= _LIMIT:
                return None
            rhs = None
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                name, node = "neg", node.operand
            elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
                name, rhs, node = _BINARY[type(node.op)], node.right, node.left
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and not node.keywords
                and node.func.attr in _METHODS
            ):
                name = node.func.attr
                if len(node.args) != (0 if name in _UNARY else 1):
                    return None
                rhs = node.args[0] if node.args else None
                node = node.func.value
            else:
                return None
            index = literal = None
            if rhs is not None:
                if isinstance(rhs, ast.Name) and rhs.id in slots:
                    index = slots[rhs.id]
                elif (
                    isinstance(rhs, ast.Constant)
                    and type(rhs.value) in (int, float)
                    and -65504 <= rhs.value <= 65504
                    and math.isfinite(rhs.value)
                ):
                    literal = rhs.value
                else:
                    return None
            reversed_steps.append((name, index, literal))
        if first is None:
            if node.id not in slots:
                return None
            first = slots[node.id]
        elif node.id != pending:
            return None
        steps.extend(reversed(reversed_steps))
        pending = target
    if not steps:
        return None
    return Pointwise(first, tuple(steps))
