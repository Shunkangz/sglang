"""Arms the stage recorder in every Python process of an engine.

    PYTHONPATH=<repo>/python/sglang/srt/live_update/site:$PYTHONPATH \
    SGLANG_LIVE_UPDATE_RECORD=/tmp/live-update-record  python -m sglang.launch_server ...

Python imports `sitecustomize` at startup, before any engine module. The
recorder is loaded by path under a private name, so nothing of sglang is
imported here. `sglang.srt.live_update.recorder.armed()` returns the recorder
this shim started.
"""

import os
import sys

_out_dir = os.environ.get("SGLANG_LIVE_UPDATE_RECORD")
if _out_dir and hasattr(sys, "monitoring"):
    import importlib.util

    _name = "_sglang_live_update_recorder"
    _path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "recorder.py"
    )
    _spec = importlib.util.spec_from_file_location(_name, _path)
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_name] = _module
    _spec.loader.exec_module(_module)
    _module.arm(_out_dir)
