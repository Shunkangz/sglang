# CUDA graph source updates

These tests exercise the rank-local CUDA graph API, not an HTTP server. Use a
fresh process, Python 3.12+ with `sys.monitoring`, an installed SGLang checkout
and CUDA PyTorch with `torch.cuda.graphs.register_graph_capture_end_hook`.
Run from the repository root without `python -O` (the checks use assertions).

```bash
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_LIVE_UPDATE_CUDA_GRAPH=1
export SGLANG_ENABLE_CUDA_GRAPH_DEDUP=0
python -m pytest -q test/registered/unit/live_update/
python test/manual/live_update/bench_operator_discovery.py --cycles 1000
python test/manual/live_update/bench_forward_regions.py
```

To check peer compensation on four GPUs, run:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=4 \
  test/manual/live_update/bench_operator_discovery.py --cycles 3
```

The four-rank test injects a failure on rank 3. It checks that successful
peers undo their changes, then applies two revisions, undoes both, and
rejects an uncovered edit. Each cycle compares replay and eager outputs.
The allocation delta compares live PyTorch bytes after the first and last
cycle; it does not measure all device memory.

## Applying a source change

1. Enable graph reuse **before** capture. The outer `registered` scope
   observes eligible launchers in loaded SGLang modules. Discovery never
   imports a candidate or establishes safety from a kernel name.
2. Drain requests. Give every rank the same `Plan` and complete set of
   `FileChange` objects (package-relative paths, old and new source).
   Call `source_update.apply_changes(step, plan, changes, gather=rank.gather)`
   on each rank in the test group. The caller supplies the plan; these
   scripts do not infer a production plan from a Git diff.
3. A receipt means the graph and eager bindings were published together.
   Keep the `GraphStep` alive. Use `step.undo(expected=receipt)` on every
   rank in reverse order, or retire receipts once rollback is no longer needed.
   `None` means **recapture the whole update**; no subset was installed.
   A rollback error is not a clean refusal. Stop serving that generation
   until a known-good state has been restored.

## Coverage limits

- Pointwise launchers must be plain, local tensor functions. Forward
  replacements require observed, non-aliasing, straight-line regions.
  Missing sites, stale bindings, unsupported side effects or a failed
  canary prevent reuse. A private canary must not count as a serving call.
- `bench_operator_coverage.py` uses trusted launchers and explicit legal
  input domains. Never use arbitrary random bytes as indices or routing data.
- `bench_jit_provider.py` requires Triton, CuTeDSL and FlashInfer. Change
  the provider revision when the source, ABI, dependencies or tuning policy
  change. Cache eviction must not unload code still owned by a live graph.
- `bench_backend_replacement.py` checks compatible FlashAttention instance
  replacement. Changed dispatch, KV addresses or unverified metadata require
  recapture. This does not migrate graphs between different backends.
