# `sglang.srt.live_update` -- Live Code Update (`#55337`)

Development and fast-iteration facility behind `--enable-live-update` (disabled by default in production).

## PR Stack & Dependencies

The Live Code Update implementation is split into a strictly linear PR stack (merge in order from top to bottom):

| Order | PR | Depends On | Scope |
| --- | --- | --- | --- |
| 0 (Base) | `#56515` (merged) | `main` | Pure `live_update` interfaces (`recorder`, `source_tree`, `plan`, `swap`, `stages`, `kernels`, `scheduler`, `manager`, `stage_checks`) |
| 1 | `#57166` | `main` (`#56515`) | `SourceTree`, `StageRecorder`, AST `Differ`, 6-level `Planner`, and `README.md` |
| 2 | `#57167` | `#57166` | In-process `swap`, CUDA Graph rebuild `stages`, and `TritonKernelAdapter` |
| 3 | `#57168` | `#57167` | Multi-rank `LiveUpdateManager`, `RankUpdater`, `/live_update` HTTP/control-plane wiring, and CLI |
| 4 | `#57169` | `#57168` | Surviving-HTTP `WarmRestartCoordinator` and `WeightCacheDaemon` digest guard (optional zero-copy weight reuse with `#56512`) |
| 5 | `#57880` | `#57169` | End-to-end `launch_server` wiring (`--enable-live-update` across HTTP, TP Scheduler, Detokenizer, and `WeightCacheDaemon`) |
| 6 (Optional) | `#57885` | `#57880` | `CudaJitKernelAdapter` plugin for native `sglang.kernels.jit` `.cu`/`.cuh` hot-swaps |

Linear dependency chain: `main -> #56515 -> #57166 -> #57167 -> #57168 -> #57169 -> #57880 -> #57885`.

## Scoped recording and planning

This branch implements the detection and planning layer of #57166. The manager,
swap engine and server launch wiring belong to the later PRs in the stack.
When rebasing those PRs, use `SourceTree` for all candidates, remove the
`_PlanView` import and drop the `_TreeIndex` prewarm in the HTTP host.

### Marking a resource builder

Use Python 3.12 or later for recording. Call `recorder.arm(out_dir)` before
importing engine modules, bind each process with `bind_process(role, rank)`
and call `finish_warmup()` after startup. Arming alone installs no Python
event callbacks. A synchronous builder opens a scope on each invocation.

```python
from sglang.srt.live_update.recorder import Stage, record_stage

@record_stage(Stage.BACKENDS)
def init_all_attention_backends(self):
    self.tp_worker.init_attention_backends()
```

Add the same path, qualified name and stage to `STAGE_MARKERS` for the CI
check. Use `with recorder.capture_scope(Stage.GRAPHS):` for an inline rebuild.
Decorators keep the original name and signature. Leave serving loops and
ordinary forward calls undecorated.

The first active scope installs Python start/resume callbacks and a Triton
launch hook. The last scope releases them, even on failure. Each process
accumulates the stages that used each function, including nested builders
and later graph captures. A helper used by both graph capture and weight
loading requires a weight reload. Failure, explicit disarm or incomplete
coverage prevents the fast path. The planner checks the expected process
roster and combines all ranks and the weight daemon.

Monitoring is process-wide during builds. Untagged worker threads are
conservatively charged to all concurrent scopes. Builders must join their
work before returning. Deferred builds need their own scope. Overlapping
startup weight loading and graph capture should remain disabled. Register
files consumed as raw data with `record_code_as_data(path)`. Cross-module
caches and state created outside these boundaries need an explicit reset or
a restart with fresh weights.

### Choosing an update

- `LIVE_ENTRIES` lists reviewed rank-only scheduling and forward methods.
  These can qualify when their module is loaded even if warmup never
  called them. An actual HTTP consumer or a weight observation takes priority.
- Unknown functions without evidence require a restart. A graph helper
  with no explicit serving contract also requires scheduler loop reentry.
  Backend rebuild precedes graph recapture. The caller must enable the
  relevant runtime and backend capabilities.
- Only existing synchronous Python bodies are candidates for swapping.
  Changing signatures, imports, definitions or class layout requires a
  restart and fresh weights. Native changes require a full restart.
- Preview and commit share one filesystem staging path. The active source
  digest guards the base and the candidate verifies hardlinked files before
  planning. Discard temporary trees after use.

### Discovering local edits

From an SGLang checkout with access to the isolated active package, run

```bash
PYTHONPATH=python python -m sglang.srt.live_update.git_changes /path/to/active/sglang
```

The CLI prints the active digest and changed/deleted paths. The Python API
`discover_changes(active, checkout)` returns that digest and a mapping of
relative paths to bytes or `None` for deletions. Git lists tracked and
untracked files, including ignored files covered by the engine copy rules.
Comparison uses the actual working bytes and active package, so it covers
dirty startup and reversions after a successful update. Discovery is
read-only and requires no Git repository in the server process.

### CPU verification

```bash
PYTHONPATH=python pytest -q test/registered/unit/live_update
```
