"""Live Update for a matching SGLang checkout."""

from sglang.srt.live_update.lifecycle import API_VERSION

if API_VERSION != 1:
    raise RuntimeError("Install tools/live_update from the running SGLang checkout")
