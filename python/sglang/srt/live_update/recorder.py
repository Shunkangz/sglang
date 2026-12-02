"""Stage recorder: the startup stages each function ran in.

A stage is open while its marker function runs. Every function that starts in
that time is recorded under the stage, whatever file it is in and however many
calls lie between it and the marker. That is the whole call relation the
planner needs, and it holds for calls a static call graph cannot resolve.

The recorder uses `sys.monitoring` (Python 3.12). A function reports once per
stage: its callback returns `DISABLE`, and `restart_events()` re-arms every
function when a stage opens or closes. This module imports the standard library
only, so `site/sitecustomize.py` can load it before the rest of sglang.
"""

import atexit
import json
import os
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

SCHED = "srt/managers/scheduler.py"
LOADER = "srt/model_loader/loader.py"
RUNNER = "srt/model_executor/model_runner.py"
EXPERT_PACK_LOADER = "srt/model_loader/expert_pack_loader.py"
IPC_LOADER = "srt/weight_cache/ipc_loader.py"

# Marker function -> the stage that is open while it runs. `*` is any class.
# table_check.py compares these rows with the source; run it with
# `python -m sglang.srt.live_update verify` after the scheduler changes.
STAGE_MARKERS = {
    (SCHED, "Scheduler.init_tp_model_worker"): "load_other",
    (LOADER, "_initialize_model"): "construct",
    # The whole load_model call of every loader, the bracket the weight-cache
    # daemon uses. Several loaders never call load_weights_and_postprocess.
    (LOADER, "*.load_model"): "weights",
    (EXPERT_PACK_LOADER, "ExpertPackModelLoader.load_model"): "weights",
    (IPC_LOADER, "WeightCacheModelLoader.load_model"): "weights",
    (LOADER, "*.load_weights_and_postprocess"): "weights",
    (SCHED, "Scheduler.init_memory_pools"): "pools",
    (SCHED, "Scheduler.init_all_attention_backends"): "backends",
    (SCHED, "Scheduler.init_all_cuda_graphs"): "graphs",
    (SCHED, "Scheduler.init_model_worker"): "post_capture",
    # The function the event-loop supervisor enters again. What run_event_loop
    # does before calling it runs once, so it stays under sched_init.
    (SCHED, "_dispatch_event_loop_once"): "serve",
}
# Outside every marker the stage is `boot` until this function returns, then
# `sched_init`. A process that runs it is a rank, and a rank must open every
# stage of STAGE_MARKERS before it serves: `StageRecorder.missing`.
WORKER_MARKER = (SCHED, "Scheduler.init_model_worker")
# While this runs on a thread of a serving rank, what that thread calls is `fwd`.
FORWARD_MARKER = (RUNNER, "ModelRunner.forward")
STAGES = [
    "boot",
    "load_other",
    "construct",
    "weights",
    "pools",
    "backends",
    "graphs",
    "post_capture",
    "sched_init",
    "serve",
    "fwd",
]


class StageRecorder:
    WARM_FORWARDS = 64
    """Re-arm at the entry of each of the first forward calls, so a function
    that was first seen outside the forward call can report again inside it."""
    SAMPLE_EVERY = 256
    """After that, re-arm at one forward call in this many. Draft policy: it
    bounds the cost while serving and can miss a rare path under forward."""
    MAX_CHAIN = 16

    def __init__(
        self,
        root: str,
        markers: Dict[Tuple[str, str], str] = STAGE_MARKERS,
        worker_marker: Tuple[str, str] = WORKER_MARKER,
        forward_marker: Tuple[str, str] = FORWARD_MARKER,
        exclude: Tuple[str, ...] = ("srt/live_update/",),
    ):
        self.roots = tuple(
            {os.path.abspath(root) + os.sep, os.path.realpath(root) + os.sep}
        )
        self.markers = dict(markers)
        self.worker_marker = worker_marker
        self.forward_marker = forward_marker
        self.exclude = exclude
        self.functions: Dict[str, Dict[str, List[str]]] = {}
        """`<file>::<qualname>` -> {stage: the first chain of callers seen}."""
        self.expected = [s for s in STAGES if s in set(self.markers.values())]
        self.opened: List[str] = []
        """Marker stages in the order they first opened."""
        self.stack: List[str] = ["boot"]
        self.kind = "other"
        self.forwards = 0
        self.out_dir: Optional[str] = None
        self.dirty = False
        self.tool: Optional[int] = None
        self._in_forward: Dict[int, int] = {}  # thread id -> depth
        self._info_cache: Dict[object, Optional[tuple]] = {}

    # ------------------------------------------------------------- lookups

    def _info(self, code) -> Optional[tuple]:
        """(key, (file, qualname), marker stage or None) of engine code."""
        try:
            return self._info_cache[code]
        except KeyError:
            pass
        info = None
        filename = code.co_filename
        for root in self.roots:
            if filename.startswith(root):
                rel = filename[len(root) :].replace(os.sep, "/")
                if not rel.startswith(self.exclude):
                    pair = (rel, code.co_qualname)
                    wildcard = (rel, "*." + code.co_qualname.rpartition(".")[2])
                    stage = self.markers.get(pair) or self.markers.get(wildcard)
                    info = (f"{rel}::{code.co_qualname}", pair, stage)
                break
        self._info_cache[code] = info
        return info

    def _chain(self, frame, tag: str) -> List[str]:
        """Engine functions on the stack, from the marker of `tag` down to `frame`."""
        names: List[str] = []
        for _ in range(256):
            if frame is None:
                break
            info = self._info(frame.f_code)
            if info is not None:
                _, (rel, qualname), stage = info
                names.append(rel if qualname == "<module>" else qualname)
                if stage == tag or (tag == "fwd" and info[1] == self.forward_marker):
                    break
            frame = frame.f_back
        names.reverse()
        if len(names) > self.MAX_CHAIN:
            names = names[:2] + ["..."] + names[-(self.MAX_CHAIN - 3) :]
        return names

    # ----------------------------------------------------------- callbacks

    def _on_start(self, code, offset):
        mon = sys.monitoring
        info = self._info(code)
        if info is None:
            return mon.DISABLE
        key, pair, stage = info
        keep = False
        if pair == self.forward_marker:
            thread = threading.get_ident()
            depth = self._in_forward.get(thread, 0)
            self._in_forward[thread] = depth + 1
            if depth == 0 and self.stack[-1] == "serve":
                self.forwards += 1
                n = self.forwards
                if n <= self.WARM_FORWARDS or n % self.SAMPLE_EVERY == 0:
                    mon.restart_events()
            keep = True
        elif stage is not None:
            if pair == self.worker_marker:
                self.kind = "rank"
            if stage not in self.opened:
                self.opened.append(stage)
            self.stack.append(stage)
            if stage == "serve":
                # The event loop never returns. Unwind events are not needed
                # any more, and they fire for every frame an exception leaves.
                mon.set_events(self.tool, mon.events.PY_START)
            mon.restart_events()
            keep = True
        if keep:
            mon.set_local_events(self.tool, code, mon.events.PY_RETURN)

        tag = self.stack[-1]
        if tag == "serve" and self._in_forward.get(threading.get_ident()):
            tag = "fwd"
        entry = self.functions.get(key)
        if entry is None:
            entry = self.functions[key] = {}
        if tag not in entry:
            entry[tag] = self._chain(sys._getframe(1), tag)
            self.dirty = True
        return None if keep else mon.DISABLE

    def _on_exit(self, code, offset, value):
        info = self._info(code)
        if info is None:
            return
        _, pair, stage = info
        if pair == self.forward_marker:
            thread = threading.get_ident()
            depth = self._in_forward.get(thread, 0) - 1
            if depth > 0:
                self._in_forward[thread] = depth
            else:
                self._in_forward.pop(thread, None)
        elif stage is not None:
            if len(self.stack) > 1 and self.stack[-1] == stage:
                self.stack.pop()
            if pair == self.worker_marker:
                self.stack[0] = "sched_init"
            sys.monitoring.restart_events()
            self.flush()

    # ----------------------------------------------------------- lifecycle

    def start(self) -> None:
        if not hasattr(sys, "monitoring"):
            raise RuntimeError("the stage recorder needs Python 3.12 (sys.monitoring)")
        mon = sys.monitoring
        for tool in (3, 4):  # the two ids no standard tool claims
            try:
                mon.use_tool_id(tool, "sglang-live-update")
            except ValueError:
                continue
            self.tool = tool
            break
        else:
            raise RuntimeError("no free sys.monitoring tool id")
        mon.register_callback(self.tool, mon.events.PY_START, self._on_start)
        mon.register_callback(self.tool, mon.events.PY_RETURN, self._on_exit)
        mon.register_callback(self.tool, mon.events.PY_UNWIND, self._on_exit)
        mon.set_events(self.tool, mon.events.PY_START | mon.events.PY_UNWIND)

    def stop(self) -> None:
        if self.tool is None:
            return
        mon = sys.monitoring
        mon.set_events(self.tool, 0)
        for event in (mon.events.PY_START, mon.events.PY_RETURN, mon.events.PY_UNWIND):
            mon.register_callback(self.tool, event, None)
        mon.free_tool_id(self.tool)
        self.tool = None

    # -------------------------------------------------------------- output

    def missing(self) -> List[str]:
        """Stages this rank has not opened. Until it serves, that is the rest of
        startup. Once it serves, a stage still missing means a marker no longer
        names the code that runs, and the planner stops trusting the record."""
        if self.kind != "rank":
            return []
        return [s for s in self.expected if s not in self.opened]

    def dump(self) -> dict:
        functions = {k: dict(v) for k, v in dict(self.functions).items()}
        return {
            "version": 1,
            "pid": os.getpid(),
            "argv": [str(a) for a in sys.argv[:4]],
            "kind": self.kind,
            "complete": True,
            "stage": self.stack[-1],
            "opened": list(self.opened),
            "missing": self.missing(),
            "forwards": self.forwards,
            "functions": functions,
        }

    def flush(self) -> None:
        if self.out_dir is None or not self.dirty:
            return
        self.dirty = False
        path = os.path.join(self.out_dir, f"record-{os.getpid()}.json")
        with open(path + ".tmp", "w") as f:
            json.dump(self.dump(), f)
        os.replace(path + ".tmp", path)

    def _flush_loop(self, interval_s: float) -> None:
        while True:
            time.sleep(interval_s)
            self.flush()


# The armed recorder lives on `sys`, because the shim loads this file under a
# private module name and a later `import` of the package creates a second module.
_SLOT = "_sglang_live_update_recorder"


def arm(out_dir: str, flush_s: float = 2.0) -> StageRecorder:
    """Start recording this process. The record is written to
    `<out_dir>/record-<pid>.json` when a stage closes, every `flush_s` seconds
    while there is something new, and at exit."""
    if armed() is None:
        package = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        recorder = StageRecorder(package)
        os.makedirs(out_dir, exist_ok=True)
        recorder.out_dir = out_dir
        recorder.start()
        atexit.register(recorder.flush)
        threading.Thread(
            target=recorder._flush_loop,
            args=(flush_s,),
            daemon=True,
            name="live-update-recorder",
        ).start()
        setattr(sys, _SLOT, recorder)
    return armed()


def armed() -> Optional[StageRecorder]:
    return getattr(sys, _SLOT, None)


def load_records(paths: List[str]) -> List[dict]:
    """Records from files, or from every `record-*.json` of a directory."""
    files: List[str] = []
    for path in paths:
        if os.path.isdir(path):
            files += sorted(
                os.path.join(path, name)
                for name in os.listdir(path)
                if name.startswith("record-") and name.endswith(".json")
            )
        else:
            files.append(path)
    records = []
    for path in files:
        with open(path) as f:
            data = json.load(f)
        if "functions" not in data and "tags" in data:
            # The probe recorder's dump: a few functions of one rank.
            functions = {k: {s: [] for s in v} for k, v in data["tags"].items()}
            data = {"kind": "rank", "complete": False, "functions": functions}
        data["path"] = path
        records.append(data)
    return records
