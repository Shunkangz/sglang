"""Command line of the draft: `python -m sglang.srt.live_update <command>`.

stages                      the marker function of each stage
verify                      whether the stage table still matches the source
summary RECORD...           what each recorded process ran, by stage and level
check --record RECORD [FILE...]   the level of the edits in the working tree
"""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter

from sglang.srt.live_update import plan, recorder, table_check

PACKAGE = "python/sglang/"


def _git(root: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", root, *args], capture_output=True, text=True)


def _changes(root: str, base: str, paths):
    """(path under the package, old source, new source) of each changed file."""
    if not paths:
        listed = _git(root, "diff", "--name-only", base, "--", PACKAGE)
        paths = [p for p in listed.stdout.splitlines() if p]
    changes = []
    for path in paths:
        path = os.path.relpath(os.path.abspath(path), root).replace(os.sep, "/")
        if not path.startswith(PACKAGE):
            print(f"skipped {path}: not under {PACKAGE}", file=sys.stderr)
            continue
        shown = _git(root, "show", f"{base}:{path}")
        old = shown.stdout if shown.returncode == 0 else None
        full = os.path.join(root, path)
        new = open(full).read() if os.path.isfile(full) else None
        if path.endswith(".py"):
            changes.append((path[len(PACKAGE) :], old, new))
        elif old != new:
            # Kernel sources and other files have no differ yet.
            changes.append((path[len(PACKAGE) :], None, None))
    return changes


def cmd_stages(args) -> None:
    for (path, qualname), stage in recorder.STAGE_MARKERS.items():
        print(f"{stage:13s} open while {qualname} runs  ({path})")
    path, qualname = recorder.FORWARD_MARKER
    print(f"{'fwd':13s} on a thread inside {qualname}, while serving  ({path})")
    print("boot          outside every marker, until init_model_worker returns")
    print(
        "sched_init    outside every marker, after init_model_worker returns, "
        "including run_event_loop until it dispatches"
    )


def cmd_verify(args) -> None:
    problems = table_check.check(table_check.package_root())
    for problem in problems:
        print(f"stale   {problem}")
    if problems:
        sys.exit(1)
    steps = sum(map(len, table_check.REVIEWED_STEPS.values()))
    print(
        f"the stage table matches the source: {len(recorder.STAGE_MARKERS)} rows, "
        f"{steps} reviewed steps, every model loader opens the weights stage"
    )


def cmd_summary(args) -> None:
    for record in recorder.load_records(args.records):
        functions = {
            k: v for k, v in record["functions"].items() if "<" not in k.split("::")[1]
        }
        stages = Counter(s for v in functions.values() for s in v)
        levels = Counter(plan.level_of(v) for v in functions.values())
        print(
            f"{record['path']}: {record.get('kind')} process, pid {record.get('pid')}, "
            f"{len(functions)} functions ran, {record.get('forwards', 0)} forward calls"
        )
        print("  by stage:", ", ".join(f"{s} {stages[s]}" for s in recorder.STAGES))
        if record.get("kind") == "rank":
            print(
                "  by level:", ", ".join(f"{k} {levels[k]}" for k in plan.LEVELS[1:5])
            )


def cmd_check(args) -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    root = _git(here, "rev-parse", "--show-toplevel").stdout.strip()
    result = plan.plan(
        _changes(root, args.base, args.paths), recorder.load_records(args.record)
    )
    print(
        json.dumps(result, indent=1)
        if args.json
        else plan.format_plan(result, args.why)
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m sglang.srt.live_update")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("stages", help="the marker function of each stage")
    sub.add_parser("verify", help="whether the stage table still matches the source")
    summary = sub.add_parser("summary", help="what each recorded process ran")
    summary.add_argument("records", nargs="+")
    check = sub.add_parser("check", help="the level of the edits in the working tree")
    check.add_argument(
        "--record",
        action="append",
        required=True,
        help="a record file or directory; repeat the option for more",
    )
    check.add_argument("--base", default="HEAD", help="the revision the engine runs")
    check.add_argument(
        "--why", action="store_true", help="print the first call chain per stage"
    )
    check.add_argument("--json", action="store_true")
    check.add_argument(
        "paths", nargs="*", help="default: every file changed since --base"
    )
    args = parser.parse_args()
    {
        "stages": cmd_stages,
        "verify": cmd_verify,
        "summary": cmd_summary,
        "check": cmd_check,
    }[args.command](args)


if __name__ == "__main__":
    main()
