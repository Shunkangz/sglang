"""Diff two versions of a Python file by definition, not by line.

Names are qualified names: the ``co_qualname`` of a function's code object,
which is also the key the stage record files it under. Comments, blank lines
and line numbers do not count.
"""

from __future__ import annotations

import ast
import copy
from collections import defaultdict
from typing import Optional

import msgspec

from sglang.srt.live_update.source_tree import _strip_docstrings


class AddedFunction(msgspec.Struct, frozen=True, kw_only=True):
    """A new module-private helper whose stage obligation derives from its callers."""

    qualname: str
    callers: tuple[str, ...] = ()
    has_unknown_callers: bool = False


class ImportChange(msgspec.Struct, frozen=True, kw_only=True):
    """An added or updated absolute import binding in a Python module."""

    module: str
    bound_name: str
    imported_name: Optional[str] = None
    used_only_by: tuple[str, ...] = ()


class FileDiff(msgspec.Struct, frozen=True, kw_only=True):
    """What an edit of one file changes, and what it refuses."""

    changed: tuple[str, ...] = ()
    added: tuple[AddedFunction, ...] = ()
    imports: tuple[ImportChange, ...] = ()
    kernel_functions: tuple[tuple[str, str], ...] = ()
    refused: tuple[str, ...] = ()
    refused_functions: tuple[str, ...] = ()


_TRANSPARENT_DECORATORS: frozenset[str] = frozenset(
    {
        "staticmethod",
        "classmethod",
        "property",
        "abstractmethod",
        "abc.abstractmethod",
        "override",
        "typing.override",
        "final",
        "typing.final",
        "contextmanager",
        "contextlib.contextmanager",
        "wraps",
        "functools.wraps",
        "torch.no_grad",
        "torch.inference_mode",
        "capacity_decision",
    }
)


def _is_immutable_literal(expr: Optional[ast.AST]) -> bool:
    if expr is None:
        return False
    if isinstance(expr, ast.Constant):
        return True
    if (
        isinstance(expr, ast.UnaryOp)
        and isinstance(expr.op, (ast.UAdd, ast.USub))
        and isinstance(expr.operand, ast.Constant)
    ):
        return True
    if isinstance(expr, ast.Tuple):
        return all(_is_immutable_literal(e) for e in expr.elts)
    return False


def _decorator_name(dec: ast.expr) -> str:
    target = dec.func if isinstance(dec, ast.Call) else dec
    return ast.unparse(target)


def _classify_decorators(fn: ast.AST) -> tuple[str, str]:
    """Return ('plain' | 'kernel' | 'opaque', kernel_family_or_reason)."""
    kernel_family = ""
    for dec in fn.decorator_list:
        dname = _decorator_name(dec)
        if f".{dname}".endswith(
            (".triton.jit", ".triton.autotune", ".triton.heuristics")
        ):
            kernel_family = "triton.jit"
        elif "cute.kernel" in dname or "cute.jit" in dname:
            kernel_family = "cute.kernel"
        elif "flydsl" in dname.lower():
            kernel_family = "flydsl"
        elif dname in _TRANSPARENT_DECORATORS or dname.endswith(
            (".setter", ".getter", ".deleter")
        ):
            continue
        else:
            return "opaque", dname
    if kernel_family:
        return "kernel", kernel_family
    return "plain", ""


def _has_forbidden_body_constructs(old_fn: ast.AST, new_fn: ast.AST) -> Optional[str]:
    if isinstance(old_fn, ast.AsyncFunctionDef) or isinstance(
        new_fn, ast.AsyncFunctionDef
    ):
        return "async_function"
    for tag, fn in (("old", old_fn), ("new", new_fn)):
        for sub in ast.walk(fn):
            if sub is not fn and isinstance(
                sub, (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            if isinstance(sub, (ast.Yield, ast.YieldFrom)):
                return f"{tag}_generator"
            if isinstance(sub, (ast.Global, ast.Nonlocal)):
                return f"{tag}_global_or_nonlocal"

    def _nested_dumps(root_fn: ast.AST) -> list[tuple[str, str]]:
        items: list[tuple[str, str]] = []
        for sub in ast.walk(root_fn):
            if sub is not root_fn and isinstance(
                sub, (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                items.append((sub.name, ast.dump(sub)))
            elif isinstance(sub, ast.Lambda):
                items.append(("<lambda>", ast.dump(sub)))
        return items

    if _nested_dumps(old_fn) != _nested_dumps(new_fn):
        return "nested_function_changed"
    return None


def _dict_cache_writers(tree: ast.Module) -> set[str]:
    _mod_ctors = {
        "dict",
        "defaultdict",
        "OrderedDict",
        "WeakKeyDictionary",
        "WeakValueDictionary",
        "set",
        "list",
    }
    mutators = {"setdefault", "update", "add", "append", "extend", "pop", "clear"}

    def _call_name(call: ast.Call) -> str:
        if isinstance(call.func, ast.Name):
            return call.func.id
        return call.func.attr if isinstance(call.func, ast.Attribute) else ""

    containers: set[str] = set()
    for st in tree.body:
        if not isinstance(st, (ast.Assign, ast.AnnAssign)):
            continue
        val = st.value
        if isinstance(val, (ast.Dict, ast.List, ast.Set)) or (
            isinstance(val, ast.Call) and _call_name(val) in _mod_ctors
        ):
            targets = st.targets if isinstance(st, ast.Assign) else [st.target]
            for t in targets:
                if isinstance(t, ast.Name) and not t.id.endswith("REGISTRY"):
                    containers.add(t.id)

    writers: set[str] = set()
    callees: dict[str, set[str]] = defaultdict(set)

    def _is_mod_or_self_cache(node: ast.expr) -> bool:
        while isinstance(node, ast.Subscript):
            node = node.value
        if isinstance(node, ast.Name):
            return node.id in containers
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and "cache" in node.attr.lower()
        )

    def _scan(stmts: list[ast.stmt], pfx: str = "") -> None:
        for s in stmts:
            if isinstance(s, ast.ClassDef):
                _scan(s.body, f"{pfx}{s.name}.")
            elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = f"{pfx}{s.name}"
                for n in ast.walk(s):
                    target = None
                    if isinstance(n, ast.AugAssign):
                        target = n.target
                    elif isinstance(n, (ast.Subscript, ast.Attribute)) and isinstance(
                        n.ctx, (ast.Store, ast.Del)
                    ):
                        target = n
                    elif isinstance(n, ast.Call):
                        name = _call_name(n)
                        if name:
                            callees[q].add(name)
                        if isinstance(n.func, ast.Attribute) and name in mutators:
                            target = n.func.value
                    if target is not None and _is_mod_or_self_cache(target):
                        writers.add(q)

    _scan(tree.body)
    return writers | {name for q in writers for name in callees[q]}


def _split_bodies(tree: ast.Module) -> tuple[str, dict[str, ast.FunctionDef]]:
    """Compare the entire ordered module with ordinary function bodies erased.

    Keep imports, class layout, defaults, decorators, and executable statements
    in place. Conditional definitions and overloads cannot be swapped safely.
    """
    bodies = {}
    duplicate = set()

    def visit(stmts, prefix=""):
        for node in stmts:
            if isinstance(node, ast.ClassDef):
                visit(node.body, prefix + node.name + ".")
            elif isinstance(node, ast.FunctionDef):
                name = prefix + node.name
                if name in bodies:
                    duplicate.add(name)
                bodies[name] = node

    visit(tree.body)
    for name in duplicate:
        del bodies[name]
    saved = {}
    for name, node in bodies.items():
        saved[name] = copy.copy(node)
        node.body = []
    return ast.dump(tree), saved


def diff_source(old_src: Optional[str], new_src: Optional[str]) -> FileDiff:
    """Only allow edits to existing synchronous function bodies."""
    if old_src == new_src:
        return FileDiff()
    if old_src is None or new_src is None:
        return FileDiff(refused=("<file>: added_or_deleted",))
    try:
        old, new = ast.parse(old_src), ast.parse(new_src)
        compile(new, "<live_update>", "exec")
    except (SyntaxError, ValueError) as exc:
        return FileDiff(refused=(f"<file>: syntax_error ({exc})",))

    for tree in (old, new):
        _strip_docstrings(tree)
    if ast.dump(old) == ast.dump(new):
        return FileDiff()

    cache_writers = _dict_cache_writers(old) | _dict_cache_writers(new)
    old_layout, before = _split_bodies(old)
    new_layout, after = _split_bodies(new)
    if old_layout != new_layout or before.keys() != after.keys():
        return FileDiff(refused=("<file>: structure_or_signature_changed",))

    changed, kernels, refused, unsafe = [], [], [], []
    for name, fn in after.items():
        original = before[name]
        if ast.dump(original) == ast.dump(fn):
            continue
        kind, family = _classify_decorators(fn)
        reason = _has_forbidden_body_constructs(original, fn)
        if kind == "opaque":
            reason = f"unsupported_decorator ({family})"
        if name in cache_writers or name.rsplit(".", 1)[-1] in cache_writers:
            reason = "writes_dict_cache"
        if reason:
            refused.append(f"{name}: {reason}")
            unsafe.append(name)
        elif kind == "kernel":
            kernels.append((name, family))
        else:
            changed.append(name)
    return FileDiff(
        changed=tuple(changed),
        kernel_functions=tuple(kernels),
        refused=tuple(refused),
        refused_functions=tuple(unsafe),
    )
