"""Diff two versions of a Python file by definition.

The result names the functions whose body changed and refuses every other
change. A name is the function's qualified name: the `co_qualname` of its code
object, and the key of the stage record (recorder.py). Definitions are compared
with `ast.dump`, so comments, blank lines and line numbers do not count.
"""

import ast
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

_DEF = (ast.FunctionDef, ast.AsyncFunctionDef)

# Decorators under which the function's own code object is still the code that
# runs. A changed function under any other decorator is refused.
TRANSPARENT_DECORATORS = frozenset(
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
    }
)
_PROPERTY_PARTS = (".setter", ".getter", ".deleter")


@dataclass
class FileDiff:
    changed: List[str] = field(default_factory=list)
    """Qualified names of the outermost functions whose body changed."""
    refused: List[str] = field(default_factory=list)
    """`<where>: <reason>` for every change a code swap cannot express."""
    refused_functions: List[str] = field(default_factory=list)
    """Qualified names of the functions a refusal covers: one whose signature,
    kind or decorators changed, one that was removed or renamed, and every
    function of a class whose bases, decorators or statements changed. They are
    not swapped, but their stage record still says how heavy the restart is."""


def _split(body) -> Tuple[Dict[str, list], List[str]]:
    """Definitions by name, and the dump of every other statement."""
    named: Dict[str, list] = {}
    other: List[str] = []
    for node in body:
        if isinstance(node, _DEF + (ast.ClassDef,)):
            named.setdefault(node.name, []).append(node)
        else:
            other.append(ast.dump(node))
    return named, other


def _dumps(nodes) -> List[str]:
    return [ast.dump(node) for node in nodes]


def _signature(node) -> Tuple:
    returns = ast.dump(node.returns) if node.returns else None
    return ast.dump(node.args), returns, _dumps(getattr(node, "type_params", []))


def _made_at_definition(node) -> Tuple:
    """What running a definition fixes. A function object keeps its defaults,
    annotations and decorators, and a class its bases, attributes and methods;
    a code swap replaces none of them in objects made before it."""
    if isinstance(node, ast.Lambda):
        return "lambda", ast.dump(node.args)
    if isinstance(node, ast.ClassDef):
        named, other = _split(node.body)
        parts = _dumps(node.bases + node.keywords + node.decorator_list)
        return (
            "class",
            parts,
            _dumps(getattr(node, "type_params", [])),
            other,
            sorted(named),
        )
    return type(node).__name__, _signature(node), _dumps(node.decorator_list)


def _nested(fn, qual: str) -> Dict[str, list]:
    """The functions, lambdas and classes defined inside a function, by the
    qualified name their code objects get, in source order: the swap pairs code
    objects the same way, and tells same-named lambdas apart by their order."""
    found: Dict[str, list] = {}

    def visit(node, prefix: str) -> None:
        if not isinstance(node, _DEF + (ast.Lambda, ast.ClassDef)):
            for child in ast.iter_child_nodes(node):
                visit(child, prefix)
            return
        name = "<lambda>" if isinstance(node, ast.Lambda) else node.name
        found.setdefault(prefix + name, []).append(node)
        body = node.body if isinstance(node.body, list) else [node.body]
        # Decorators, defaults, annotations and bases run in the enclosing
        # scope; only the body runs in the new one.
        for part in ast.iter_child_nodes(node):
            if not any(part is stmt for stmt in body):
                visit(part, prefix)
        scope = "." if isinstance(node, ast.ClassDef) else ".<locals>."
        for stmt in body:
            visit(stmt, prefix + name + scope)

    for stmt in fn.body:
        visit(stmt, qual + ".<locals>.")
    return found


def _nested_changes(old, new, qual: str) -> List[str]:
    """Nested definitions in both versions whose definition-time parts changed.
    A closure or lambda created before the swap keeps the old ones. A nested
    definition only one version has, or one whose count of same-named siblings
    changed, is left to the swap, which pairs code objects one to one."""
    old_nested, new_nested = _nested(old, qual), _nested(new, qual)
    changed = []
    for name, new_defs in new_nested.items():
        old_defs = old_nested.get(name)
        if old_defs is None or len(old_defs) != len(new_defs):
            continue
        if [_made_at_definition(d) for d in old_defs] != [
            _made_at_definition(d) for d in new_defs
        ]:
            changed.append(name)
    return changed


def _covered(node, qual: str) -> List[str]:
    """The code a refusal of this definition covers: the function, or the class
    body and every function defined in the class."""
    if isinstance(node, _DEF):
        return [qual]
    out = [qual]
    for child in node.body:
        if isinstance(child, _DEF + (ast.ClassDef,)):
            out += _covered(child, f"{qual}.{child.name}")
    return out


def _opaque_decorator(node) -> Optional[str]:
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        name = ast.unparse(target)
        if name not in TRANSPARENT_DECORATORS and not name.endswith(_PROPERTY_PARTS):
            return name
    return None


def _walk(old_body, new_body, prefix: str, out: FileDiff) -> None:
    old_named, old_other = _split(old_body)
    new_named, new_other = _split(new_body)
    if old_other != new_other:
        where = prefix[:-1] or "<module>"
        out.refused.append(f"{where}: statements outside def/class changed")
        if prefix:
            # A class attribute can be read by any method of the class.
            out.refused_functions.append(prefix[:-1])
            for name, defs in old_named.items():
                for node in defs:
                    out.refused_functions += _covered(node, prefix + name)
    for name in sorted(old_named.keys() - new_named.keys()):
        out.refused.append(f"{prefix}{name}: removed")
        for node in old_named[name]:
            out.refused_functions += _covered(node, prefix + name)
    for name, new_defs in new_named.items():
        qual = prefix + name
        old_defs = old_named.get(name)
        if old_defs is None:
            out.refused.append(f"{qual}: added (the draft swaps bodies only)")
        elif len(old_defs) != len(new_defs) or len(new_defs) > 1:
            # Several definitions share this name (a property and its setter,
            # overloads). Their code objects share one qualified name too.
            if _dumps(old_defs) != _dumps(new_defs):
                out.refused.append(
                    f"{qual}: one of {max(len(old_defs), len(new_defs))} "
                    "definitions with this name changed"
                )
                out.refused_functions.append(qual)
        else:
            _compare(old_defs[0], new_defs[0], qual, out)


def _compare(old, new, qual: str, out: FileDiff) -> None:
    if type(old) is not type(new):
        out.refused.append(f"{qual}: kind changed")
        out.refused_functions += _covered(old, qual)
    elif _dumps(old.decorator_list) != _dumps(new.decorator_list):
        out.refused.append(f"{qual}: decorators changed")
        out.refused_functions += _covered(old, qual)
    elif isinstance(new, ast.ClassDef):
        if _dumps(old.bases) != _dumps(new.bases) or _dumps(old.keywords) != _dumps(
            new.keywords
        ):
            out.refused.append(f"{qual}: bases changed")
            out.refused_functions += _covered(old, qual)
        else:
            _walk(old.body, new.body, qual + ".", out)
    elif ast.dump(old) != ast.dump(new):
        opaque = _opaque_decorator(new)
        nested = _nested_changes(old, new, qual)
        if _signature(old) != _signature(new):
            out.refused.append(f"{qual}: signature changed")
            out.refused_functions.append(qual)
        elif nested:
            out.refused.append(
                f"{qual}: the definition of {nested[0]} changed, and what was made "
                "from it before the swap would keep the old one"
            )
            out.refused_functions.append(qual)
        elif opaque is not None:
            out.refused.append(f"{qual}: under the decorator {opaque}")
            out.refused_functions.append(qual)
        else:
            out.changed.append(qual)


def diff_source(old_src: Optional[str], new_src: Optional[str]) -> FileDiff:
    """Compare two versions of one file. `None` stands for a file that is absent."""
    out = FileDiff()
    if old_src is None or new_src is None:
        out.refused.append("<file>: " + ("added" if old_src is None else "removed"))
        return out
    try:
        old_body, new_body = ast.parse(old_src).body, ast.parse(new_src).body
    except SyntaxError as e:
        out.refused.append(f"<file>: does not parse (line {e.lineno}): {e.msg}")
        return out
    _walk(old_body, new_body, "", out)
    # One entry per function. A body edit inside a refused class is planned as
    # a changed function, which reads the same record.
    seen, covered = set(out.changed), []
    for qual in out.refused_functions:
        if qual not in seen:
            seen.add(qual)
            covered.append(qual)
    out.refused_functions = covered
    return out
