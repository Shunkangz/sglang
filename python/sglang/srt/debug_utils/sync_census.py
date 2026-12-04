"""Count host-device synchronizations by call site.

A debugging aid for keeping the scheduler and forward-launch paths free of
CPU-GPU syncs. With ``SGLANG_SYNC_CENSUS_DIR`` set, each scheduler process turns
on torch's CUDA sync debug mode in ``warn`` and, while
``$SGLANG_SYNC_CENSUS_DIR/ON`` exists, counts every synchronizing call by its
innermost sglang frames. Creating and removing the ``ON`` file around a load
keeps model loading and warmup out of the counts. The counts are written to
``census_<pid>.json`` in that directory every two seconds, as
``{call site: count}``.

torch's sync debug mode does not see every kind of wait (event waits, for
example), so a zero count is a floor, not a proof.
"""

import json
import os
import threading
import time
import traceback
import warnings
from contextlib import contextmanager
from typing import Dict, Iterator, Optional

import torch

from sglang.srt.environ import envs

_SYNC_WARNING = "synchronizing CUDA operation"
_SKIP_FILES = (
    os.path.abspath(__file__),
    "/srt/utils/log_utils.py",
    "/site-packages/torch/",
)


class SyncCensus:
    def __init__(self, out_dir: str, *, path_filter: str = "/sglang/", depth: int = 4):
        self.out_dir = out_dir
        self.path_filter = path_filter
        self.depth = depth
        self.counts: Dict[str, int] = {}
        self._lock = threading.Lock()
        self._on = os.path.join(out_dir, "ON")
        self._path = os.path.join(out_dir, f"census_{os.getpid()}.json")
        self._saved = None

    def start(self, dump_interval_s: Optional[float] = 2.0) -> None:
        os.makedirs(self.out_dir, exist_ok=True)
        prev_show = warnings.showwarning
        self._saved = (prev_show, warnings.filters[:], torch.cuda.get_sync_debug_mode())

        def show(message, category, filename, lineno, file=None, line=None):
            if _SYNC_WARNING not in str(message):
                return prev_show(message, category, filename, lineno, file, line)
            if os.path.exists(self._on):
                site = self.site()
                with self._lock:
                    self.counts[site] = self.counts.get(site, 0) + 1

        warnings.showwarning = show
        warnings.filterwarnings("always", message=f".*{_SYNC_WARNING}.*")
        torch.cuda.set_sync_debug_mode("warn")
        if dump_interval_s:
            threading.Thread(
                target=self._dump_loop,
                args=(dump_interval_s,),
                daemon=True,
                name="sync-census",
            ).start()

    def stop(self) -> None:
        show, filters, mode = self._saved
        torch.cuda.set_sync_debug_mode(mode)
        warnings.showwarning = show
        warnings.filters[:] = filters
        self.dump()

    def site(self) -> str:
        frames = [
            f
            for f in traceback.extract_stack()
            if self.path_filter in f.filename
            and not any(skip in os.path.abspath(f.filename) for skip in _SKIP_FILES)
        ]
        return " <- ".join(
            f"{_short(f.filename)}:{f.lineno}:{f.name}"
            for f in reversed(frames[-self.depth :])
        )

    def dump(self) -> None:
        with self._lock:
            counts = dict(self.counts)
        tmp = self._path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(counts, f, indent=1, sort_keys=True)
        os.replace(tmp, self._path)

    def _dump_loop(self, interval_s: float) -> None:
        while True:
            time.sleep(interval_s)
            if self.counts:
                self.dump()


def _short(path: str) -> str:
    i = path.rfind("/sglang/")
    return path[i + len("/sglang/") :] if i >= 0 else os.path.basename(path)


def maybe_start_sync_census() -> None:
    """Start a census in this process when SGLANG_SYNC_CENSUS_DIR is set."""
    out_dir = envs.SGLANG_SYNC_CENSUS_DIR.get()
    if out_dir and torch.cuda.is_available():
        SyncCensus(out_dir).start()


@contextmanager
def no_host_sync() -> Iterator[None]:
    """Raise on any synchronizing CUDA call inside the block (for tests)."""
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev)
