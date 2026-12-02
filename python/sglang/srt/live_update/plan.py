"""From an edit to a level.

The differ gives the functions whose body changed. The stage record gives, for
the same `<file>::<qualname>` keys, the stages each function ran in. A level is
the heaviest action any of those stages asks for. No call graph is built: a
function belongs to a stage because it started while that stage was open.
"""

from typing import Dict, Iterable, List, Optional, Tuple

from sglang.srt.live_update import differ

SWAP = "swap only"
RUNTIME = "Runtime"
FORWARD = "Model Forward"
RESTART = "warm restart"
WEIGHT = "Weight"
FULL = "full restart"
LEVELS = [SWAP, RUNTIME, FORWARD, RESTART, WEIGHT, FULL]  # lightest first

RESTART_STAGES = frozenset(
    {"boot", "load_other", "construct", "pools", "post_capture", "sched_init"}
)
FORWARD_STAGES = frozenset({"backends", "graphs", "fwd"})
ACTIONS = {
    SWAP: "swap the code objects; no state was built from this code",
    RUNTIME: "swap the code objects, flush KV",
    FORWARD: "swap the code objects, release all graphs, re-run {stages}, flush KV",
    RESTART: "restart the rank processes from the new tree; "
    "weights are reused when the weight cache is on",
    WEIGHT: "restart the rank processes from the new tree and reload the weights",
    FULL: "restart the whole engine",
}


def level_of(stages: Iterable[str]) -> str:
    """The level the stage record of one function asks for."""
    stages = set(stages)
    if "weights" in stages:
        return WEIGHT
    if stages & RESTART_STAGES:
        return RESTART
    if stages & FORWARD_STAGES:
        return FORWARD
    return RUNTIME if "serve" in stages else SWAP


def lookup(
    functions: Dict[str, Dict[str, list]], key: str
) -> Optional[Dict[str, list]]:
    """Stages, each with its first call chain, of a function and of the code
    nested in it. A closure or lambda is a code object of its own, recorded as
    `outer.<locals>.inner`, while the differ reports the outer function only."""
    found: Optional[Dict[str, list]] = None
    nested = key + ".<locals>."
    for name, stages in functions.items():
        if name == key or name.startswith(nested):
            found = found if found is not None else {}
            for stage, chain in stages.items():
                found.setdefault(stage, chain)
    return found


def _ran(records: List[dict], key: str) -> Tuple[Dict[str, list], list]:
    """Stages of a function in the rank records, and the other processes that ran it."""
    stages: Dict[str, list] = {}
    others = []
    for record in records:
        hit = lookup(record["functions"], key)
        if hit is None:
            continue
        if record.get("kind") == "rank":
            for stage, chain in hit.items():
                stages.setdefault(stage, chain)
        else:
            others.append(record.get("pid"))
    return stages, others


def plan(
    changes: Iterable[Tuple[str, Optional[str], Optional[str]]], records: List[dict]
):
    """`changes`: (path under the sglang package, old source, new source).
    `records`: what `recorder.load_records` returns, one per process."""
    functions, refused, unknown = [], [], []
    complete = bool(records) and all(r.get("complete") for r in records)
    for path, old_src, new_src in changes:
        diff = differ.diff_source(old_src, new_src)
        refused += [f"{path}: {reason}" for reason in diff.refused]
        named = [(q, True) for q in diff.changed]
        named += [(q, False) for q in diff.refused_functions]
        for qualname, swappable in named:
            key = f"{path}::{qualname}"
            stages, others = _ran(records, key)
            if others:
                # Only rank processes are restarted or swapped. Code another
                # process ran (the HTTP server, the detokenizer) outlives both.
                level = FULL
            elif stages or complete:
                level = level_of(stages)
            elif swappable:
                unknown.append(key)
                continue
            else:
                continue
            if not swappable:
                # A refused function is never swapped: a warm restart at least,
                # and its record says whether the weights or the engine go too.
                level = max(level, RESTART, key=LEVELS.index)
            functions.append(
                {
                    "function": key,
                    "level": level,
                    "stages": stages,
                    "other_processes": others,
                    "swappable": swappable,
                }
            )
    levels = [f["level"] for f in functions]
    if refused or unknown:
        # A structural edit, or a function no record can speak for.
        levels.append(RESTART)
    level = max(levels, key=LEVELS.index) if levels else SWAP
    rerun: List[str] = []
    if level == FORWARD:
        ran_in_backends = any("backends" in f["stages"] for f in functions)
        rerun = ["backends", "graphs"] if ran_in_backends else ["graphs"]
    return {
        "level": level,
        "action": ACTIONS[level].format(stages=" and ".join(rerun)),
        "rerun": rerun,
        "functions": functions,
        "refused": refused,
        "unknown": unknown,
    }


def format_plan(result: dict, why: bool = False) -> str:
    """The plan as text. `why` adds the first call chain seen in each stage."""
    lines = []
    for reason in result["refused"]:
        lines.append(f"differ  refused: {reason}")
    for key in result["unknown"]:
        lines.append(f"record  no entry for {key}, and the records are partial")
    for f in result["functions"]:
        where = ", ".join(f["stages"]) or "no stage: it never ran in a rank"
        if f["other_processes"]:
            where = f"a process that is not a rank (pid {f['other_processes'][0]})"
        what = "body changed" if f["swappable"] else "refused function"
        lines.append(f"differ  {what}: {f['function']}")
        lines.append(f"record  ran in: {where}  ->  {f['level']}")
        if why:
            for stage, chain in f["stages"].items():
                if chain:
                    lines.append(f"          {stage:12s} {' > '.join(chain)}")
    lines.append(f"level   {result['level']}: {result['action']}")
    return "\n".join(lines)
