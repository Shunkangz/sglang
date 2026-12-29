"""Process boundaries and lifecycle stages for Live Update."""

from __future__ import annotations

from sglang.srt.live_update.lifecycle import STAGE_LEVEL, Level

FRAMEWORK_SELF_PREFIXES = ("srt/live_update/",)
STARTUP_ONLY_PREFIXES = (
    "__init__.py",
    "launch_server.py",
    "cli/",
    "rust_server/",
    "srt/rust_server/",
    "srt/server_args.py",
    "srt/arg_groups/",
    "srt/environ.py",
    "kernels/aot/",
)
# Multimodal processors and image/video helpers can run inside persistent
# multiprocessing worker pools outside HTTP/Detokenizer/Rank.
MULTIMODAL_POOL_PREFIXES = (
    "srt/multimodal/",
    "srt/managers/multimodal_",
    "srt/managers/mm_utils.py",
    "kernels/ops/mm/",
)
DEVELOPMENT_PREFIXES = ("test/", "benchmark/")

FORWARD_BOUNDARY_PREFIXES = ("srt/", "kernels/")

INITIALIZERS = frozenset(
    {
        "__init__",
        "__new__",
        "__post_init__",
        "load_weights",
        "create_weights",
        "process_weights_after_loading",
    }
)
FORWARD_STAGES = frozenset(
    s for s, level in STAGE_LEVEL.items() if level == Level.MODEL_FORWARD
)
STARTUP_STAGES = frozenset(
    s for s, level in STAGE_LEVEL.items() if level == Level.WARM_RESTART
)


def is_startup_only(path: str) -> bool:
    return path.startswith(FRAMEWORK_SELF_PREFIXES) or path.startswith(
        STARTUP_ONLY_PREFIXES
    )


def is_multimodal_pool_module(path: str) -> bool:
    return path.startswith(MULTIMODAL_POOL_PREFIXES)
