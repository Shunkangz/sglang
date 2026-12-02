"""Replace the code objects of changed functions in a loaded module.

Every module, class and function keeps its identity; only `function.__code__`
changes. A bound method saved in a dispatch table, a closure created earlier and
a caller in another file all run the new body on their next call, so no caller
has to be found. A frame that is already running keeps its old code.
"""

import gc
import sys
import types
from dataclasses import dataclass
from typing import Dict, List, Tuple

from sglang.srt.live_update import differ


class Refused(Exception):
    """The edit cannot be expressed as a code swap."""


@dataclass
class SwapReport:
    changed: List[str]
    functions_swapped: int
    still_running_old: List[Tuple[int, str]]
    """(thread id, qualified name) of frames that keep running the old code."""
    undo: List[Tuple[types.FunctionType, types.CodeType]]


def _collect(code: types.CodeType, out: Dict[str, List[types.CodeType]]) -> None:
    out.setdefault(code.co_qualname, []).append(code)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            _collect(const, out)


def _under(qualname: str, roots: List[str]) -> bool:
    return any(qualname == r or qualname.startswith(r + ".<locals>.") for r in roots)


def _live_functions(filename: str, roots: List[str]) -> List[types.FunctionType]:
    """Every function object compiled from `filename` under a changed function.
    The engine freezes the GC heap after startup, which hides its objects from
    `gc.get_objects`, so the scan unfreezes first."""
    frozen = gc.get_freeze_count()
    if frozen:
        gc.unfreeze()
    try:
        return [
            obj
            for obj in gc.get_objects()
            if type(obj) is types.FunctionType
            and obj.__code__.co_filename == filename
            and _under(obj.__code__.co_qualname, roots)
        ]
    finally:
        if frozen:
            gc.freeze()


def _live_frames(codes) -> List[Tuple[int, str]]:
    hits = []
    for thread_id, frame in sys._current_frames().items():
        while frame is not None:
            if frame.f_code in codes:
                hits.append((thread_id, frame.f_code.co_qualname))
            frame = frame.f_back
    return hits


def apply(module: types.ModuleType, old_src: str, new_src: str) -> SwapReport:
    """Swap the functions of `module` whose body differs between the two sources.
    `old_src` must be the source the module was loaded from."""
    diff = differ.diff_source(old_src, new_src)
    if diff.refused:
        raise Refused(diff.refused)
    # The same file name as before: the stage record is keyed by it.
    filename = module.__file__
    old_codes: Dict[str, List[types.CodeType]] = {}
    new_codes: Dict[str, List[types.CodeType]] = {}
    _collect(compile(old_src, filename, "exec"), old_codes)
    _collect(compile(new_src, filename, "exec"), new_codes)

    pairs = []
    for fn in _live_functions(filename, diff.changed):
        qual = fn.__code__.co_qualname
        # Lambdas and comprehensions of one function share a qualified name.
        # They are matched by their order in the file.
        olds = sorted(old_codes.get(qual, []), key=lambda c: c.co_firstlineno)
        news = sorted(new_codes.get(qual, []), key=lambda c: c.co_firstlineno)
        lines = [c.co_firstlineno for c in olds]
        if len(olds) != len(news) or len(set(lines)) != len(lines):
            raise Refused([f"{qual}: cannot match its code objects one to one"])
        if fn.__code__.co_firstlineno not in lines:
            raise Refused([f"{qual}: the loaded code is not from the old source"])
        new = news[lines.index(fn.__code__.co_firstlineno)]
        if new.co_freevars != fn.__code__.co_freevars:
            raise Refused([f"{qual}: closure variables changed"])
        pairs.append((fn, new))

    undo = [(fn, fn.__code__) for fn, _ in pairs]
    for fn, new in pairs:
        fn.__code__ = new
    return SwapReport(
        changed=list(diff.changed),
        functions_swapped=len(pairs),
        still_running_old=_live_frames({code for _, code in undo}),
        undo=undo,
    )


def rollback(report: SwapReport) -> None:
    for fn, code in report.undo:
        fn.__code__ = code
