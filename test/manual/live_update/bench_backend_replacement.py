"""Single GB300: python test/manual/live_update/bench_backend_replacement.py

Run real Qwen3 FA4 prefill + decode through Engine.generate. No graph replay
is launched by the test itself. Observe exactly the runner serving requests.
"""

import gc
import json
import os
import tempfile
import time
import weakref
from collections import Counter
from pathlib import Path
from unittest.mock import patch

SIZES = (1, 4)
TOKENS = 16
_replays = Counter()
_runner = _step = _hook = _old = _receipt = None


def start():
    """Development RPC functions execute in the idle scheduler process."""
    from sglang.srt.live_update.cuda_graph.step import GraphStep
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
        FullCudaGraphBackend,
    )

    global _step, _hook
    _step = GraphStep()
    replay = FullCudaGraphBackend.replay

    def observe(full, shape_key, *args, **kwargs):
        global _runner
        decode = full._cuda_graph_runner
        runner = decode.model_runner
        assert runner.decode_cuda_graph_runner is decode
        assert _runner is None or _runner is runner
        _runner = runner
        fa = runner.attn_backend
        assert fa.fa_impl_ver == 4 and fa is decode.attn_backend
        assert fa.forward_metadata is fa.decode_cuda_graph_metadata[shape_key.size]
        out = replay(full, shape_key, *args, **kwargs)
        _replays[shape_key.size] += 1
        return out

    _hook = patch.object(FullCudaGraphBackend, "replay", observe)
    _hook.start()


def sample():
    import torch

    torch.cuda.synchronize()
    assert _runner is not None and all(_replays[s] > 0 for s in SIZES), _replays
    fa = _runner.attn_backend
    full = _runner.decode_cuda_graph_runner.backend
    result = dict(
        replays=dict(_replays),
        backend=id(fa),
        execs={
            key.size: int(g.raw_cuda_graph_exec()) for key, g in full._graphs.items()
        },
        page_tables=[
            fa.decode_cuda_graph_metadata[s].page_table.data_ptr() for s in SIZES
        ],
        kv=[
            buf.data_ptr()
            for buf in (*fa.token_to_kv_pool.k_buffer, *fa.token_to_kv_pool.v_buffer)
        ],
        allocated=torch.cuda.memory_allocated(),
    )
    _replays.clear()
    return result


def refuse():
    """Inject a real foreign CUDA allocation only into the detached candidate."""
    from sglang.srt.live_update.backend_reuse import REFRESH
    from sglang.srt.live_update.cuda_graph.spec import GraphAction, GraphUpdateRefused

    old = _runner.attn_backend
    decision = _step.decide_backend(plan=REFRESH, runner=_runner, replace_instance=True)
    assert decision.action is GraphAction.KEEP, (
        decision,
        type(old.token_to_kv_pool),
        vars(old).keys(),
    )
    candidate = _step._backend_reuse[1].candidate
    meta = old.decode_cuda_graph_metadata
    candidate.decode_cuda_graph_metadata = dict(
        meta, page_table=meta["page_table"].clone()
    )
    try:
        _step.rebuild()
    except GraphUpdateRefused:
        assert _step.graph_plan.action is GraphAction.RECAPTURE
        assert (
            _runner.attn_backend is old is _runner.decode_cuda_graph_runner.attn_backend
        )
        assert not _step.pending
        return "recapture"
    raise AssertionError("published a foreign page table")


def replace():
    import torch

    from sglang.srt.live_update.backend_reuse import REFRESH
    from sglang.srt.live_update.cuda_graph.spec import GraphAction

    global _old, _receipt
    _old = weakref.ref(_runner.attn_backend)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    decision = _step.decide_backend(plan=REFRESH, runner=_runner, replace_instance=True)
    assert decision.action is GraphAction.KEEP, (
        decision,
        type(_runner.token_to_kv_pool),
        vars(_old()).keys(),
    )
    assert not _step.stage_rerun(REFRESH)
    prepared = time.perf_counter()
    _receipt = _step.rebuild()
    end = time.perf_counter()
    fa = _runner.attn_backend
    assert fa is not _old() and fa is _runner.decode_cuda_graph_runner.attn_backend
    assert fa._fa_kernels is not _old()._fa_kernels
    assert fa.decode_cuda_graph_metadata is _old().decode_cuda_graph_metadata
    assert fa.forward_metadata is None
    return dict(
        prepare_ms=1000 * (prepared - begin), publish_ms=1000 * (end - prepared)
    )


def undo():
    removed = weakref.ref(_runner.attn_backend)
    _step.undo(expected=_receipt)
    assert (
        _runner.attn_backend is _old() is _runner.decode_cuda_graph_runner.attn_backend
    )
    gc.collect()
    assert removed() is None and not _step.pending


def retire():
    assert _step.retire() == 1
    assert _receipt.retired and not _step.pending and not _step._backend_replacements
    gc.collect()
    # Other SGLang debug hooks may independently hold the boot instance.
    return dict(old_collected=_old() is None)


def stop():
    _hook.stop()


def run(engine, directory):
    def call(name):
        path = Path(directory) / f"{time.monotonic_ns()}.json"
        engine.collective_rpc(
            "live_update_cuda_graph",
            op="call",
            fn=f"bench_backend_replacement:{name}",
            out=str(path),
        )
        return json.loads(path.read_text())["value"]

    def generate():
        outputs = []
        for bs in SIZES:
            result = engine.generate(
                input_ids=[list(range(100 + i, 132 + 2 * i)) for i in range(bs)],
                sampling_params=dict(
                    temperature=0, ignore_eos=True, max_new_tokens=TOKENS
                ),
            )
            if isinstance(result, dict):
                result = [result]
            assert len(result) == bs and all(
                len(r["output_ids"]) == TOKENS for r in result
            )
            outputs.extend(r["output_ids"] for r in result)
        return outputs, call("sample")

    call("start")
    try:
        reference, base = generate()
        for action in ("refuse", "replace", "undo", "replace", "retire"):
            timing = call(action)
            result, current = generate()
            assert result == reference, action
            assert (current["backend"] == base["backend"]) == (
                action in ("refuse", "undo")
            )
            assert all(current[k] == base[k] for k in ("execs", "page_tables", "kv"))
            print(
                "RESULT",
                action,
                timing,
                current["replays"],
                current["allocated"],
                flush=True,
            )
    finally:
        call("stop")


if __name__ == "__main__":
    os.environ["SGLANG_LIVE_UPDATE_CUDA_GRAPH"] = "1"
    os.environ["SGLANG_ENABLE_CUDA_GRAPH_DEDUP"] = "0"
    os.environ["SGLANG_ENABLE_METADATA_GLUE_GRAPH"] = "0"
    import sglang as sgl

    engine = sgl.Engine(
        model_path=os.environ.get("MODEL", "Qwen/Qwen3-0.6B"),
        attention_backend="fa4",
        dtype="bfloat16",
        random_seed=42,
        disable_radix_cache=True,
        disable_flashinfer_autotune=True,
        cuda_graph_backend_prefill="disabled",
        cuda_graph_backend_decode="full",
        cuda_graph_bs_decode=list(SIZES),
        max_total_tokens=32768,
    )
    try:
        with tempfile.TemporaryDirectory() as directory:
            run(engine, directory)
    finally:
        engine.shutdown()
