# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoint for live code update (``python -m sglang.srt.live_update``).

Subcommands:
  * ``stages``   print the startup stage marker table (``recorder.py``)
  * ``verify``   check that the stage table matches SGLang source (Part 1.5)
  * ``summary``  summarize persisted process stage records (Part 1.3)
  * ``check``    plan edits against a running server or local records (Part 1.4/1.6)
  * ``prepare``  build edited native kernels in the background (Part 4)
  * ``commit``   apply a planned live update transaction (Part 3/5)
  * ``rollback`` roll back a pending prepare or last committed update (Part 3)
  * ``restart``  warm-restart rank processes from the candidate tree (Part 2)
  * ``status``   query ``/server_info`` live-update status (Part 1.6)
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from sglang.srt.live_update import recorder, table_check


def _cmd_stages(_args: argparse.Namespace) -> int:
    for (path, qualname), stage in recorder.STAGE_MARKERS.items():
        print(f"{stage.value:13s} open while {qualname} runs  ({path})")
    path, qualname = recorder.FORWARD_MARKER
    print(f"{'fwd':13s} on a thread inside {qualname}, while serving  ({path})")
    print("boot          outside every marker, until init_model_worker returns")
    print(
        "sched_init    outside every marker, after init_model_worker returns, "
        "including run_event_loop until it dispatches"
    )
    return 0


def _cmd_verify(_args: argparse.Namespace) -> int:
    problems = table_check.check_stage_table()
    for problem in problems:
        print(f"stale   [{problem.category}] {problem.location}: {problem.message}")
    return 1 if problems else 0


def _cmd_unimplemented(args: argparse.Namespace) -> int:
    raise NotImplementedError(
        f"CLI subcommand {args.command!r} lands with sgl-project/sglang#55337"
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the ``python -m sglang.srt.live_update`` argument parser."""
    parser = argparse.ArgumentParser(prog="python -m sglang.srt.live_update")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("stages", help="print the marker function of each stage")
    sub.add_parser("verify", help="verify the stage table against SGLang source")

    summary = sub.add_parser("summary", help="summarize recorded stage files")
    summary.add_argument("records", nargs="+")

    for name, help_text in (
        ("check", "plan edits against records or a running server"),
        ("prepare", "build edited native kernels in the background"),
        ("commit", "apply a planned live update transaction"),
        ("rollback", "roll back a pending prepare or committed update"),
        ("restart", "warm-restart rank processes from candidate edits"),
        ("status", "show live-update status from /server_info"),
    ):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("--url", default=None, help="running server base URL")
        cmd.add_argument("--admin-key", default=None, help="admin API bearer token")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "stages": _cmd_stages,
        "verify": _cmd_verify,
    }
    return handlers.get(args.command, _cmd_unimplemented)(args)


if __name__ == "__main__":
    raise SystemExit(main())
