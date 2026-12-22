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

## Design Summary (v3 Hardened Architecture)

1. **Always-On Monitoring (`Mode A`) + Triton Runtime Provenance + Permanent `disarm()` Gap Latch**:
   - Python 3.12 `sys.monitoring` (`PY_START | PY_UNWIND`) is armed across `HTTP`, `Detokenizer`, all `TP Ranks`, and `WeightCacheDaemon` from process start, alongside an idempotent lazy `JITFunction.run` hook recording live Triton kernel launches and reachable cross-file `@triton.jit` device helpers into `StageRecord.functions` / `loaded_kernels`.
   - After `/health` 200, a 4-step bounded warmup plus `/flush_cache` seals startup coverage (`recorder.finish_warmup()`) while keeping monitoring armed so every developer test automatically records new paths for subsequent iterations.
   - Calling `recorder.disarm()` restores `0.0%` benchmark overhead and **permanently latches `StageRecord.monitoring_gap = True`** on that process: any subsequent `/live_update` automatically falls back to conservative restart (`WARM_RESTART` for Rank/Detokenizer, `FULL_RESTART` for HTTP, `WEIGHT` + `reload_weights=True` for WeightCacheDaemon) until the process is replaced.
2. **Observed-Only Live Swap + Live Object Validation + Fail-Fast Daemon Refresh**:
   - In-process `swap.apply()` runs **only on rank processes** and **only** for compatible edits with recorded rank observations (`obs != {}`), after live pre-mutation validation of actual `fn.__defaults__`, `fn.__kwdefaults__` (rejecting mutable containers while allowing `Enum`, `torch.dtype`, `type`, `object()` sentinels), and `fn.__closure__` cells.
   - `WarmRestartCoordinator` validates daemon refresh requirements **before stopping the watchdog or killing workers**, failing fast if `reload_weights=True` (or a weight digest mismatch) lacks `refresh_weight_daemon_fn`.
   - Unobserved cold worker functions (`obs == {}`), structural changes, container-cache writers, and newly added `.py` files conservatively escalate to `WARM_RESTART` (HTTP stays up, workers respawn and zero-copy reuse `WeightCacheDaemon` when `reload_weights=False`).
   - Source files registered via `recorder.record_code_as_data(path)` invalidate on **raw-byte changes before the AST no-op shortcut**.
   - True HTTP/parent edits escalate to `FULL_RESTART`; weight/quantization/LoRA/RoPE producer changes set `reload_weights=True` independently of restart level.

## Explicit Boundaries & Usage Rules

The following remaining dynamic Python / CUDA edge cases are handled by explicit developer rules rather than speculative static heuristics:

1. **Supported Configurations**: Single-node TP (`dp_size == 1`), Python 3.12+, development/debugging only, with canonical `typing.TYPE_CHECKING` kept `False` at runtime. Unsupported modes (e.g., speculative decoding) are rejected at launch validation.
2. **Cross-Module Plain-Dict / Closure Caches**:
   - `@functools.lru_cache` / `@functools.cache` wrappers in loaded `sglang.*` modules are cleared automatically on swap/rebuild (`stages.clear_sglang_lru_caches()`).
   - Functions that mutate same-file module-level mutable containers (`dict`/`defaultdict`/`set`/`list`) or `self.*cache*` attributes are conservatively escalated to `WARM_RESTART` by `differ.py`.
   - If a function's return value is stored **cross-module** in an unregistered plain `dict`, global, or closure, register a callback via `ResetRegistry.register_reset()` or trigger a manual worker restart:
     `POST /live_update {"phase": "restart", "target_digest": "<active_digest>"}` (or pass `"files": {...}`).
3. **Uninstrumented Source-as-Data Readers**:
   - Explicit source consumers should call `recorder.record_code_as_data(path)` (raw-byte changes then automatically force restart).
   - If an edit changes code read by an uninstrumented `inspect.getsource()` or `Path.read_bytes()` consumer, trigger `phase="restart"`.
4. **Custom Precomputed Buffers Outside `Stage.WEIGHTS`**:
   - If you edit a custom tensor-computation formula outside `Stage.WEIGHTS` and outside weight/quant/LoRA/config directories, force a fresh weight generation via:
     `POST /live_update {"phase": "restart", "target_digest": "<active_digest>", "force_reload_weights": true}`.
5. **Newly Added `.py` Files**:
   - Adding a new worker `.py` file always triggers at least `WARM_RESTART` on the first commit (or `FULL_RESTART` for HTTP packages; `reload_weights=True` for weight/model-registry paths) so `pkgutil` / dynamic registries discover it cleanly.
   - Once the fresh worker executes the new functions during your test request, subsequent body edits qualify for in-process `RUNTIME` / `MODEL_FORWARD` live updates automatically.
6. **Bounded Source History**:
   - The parent retains the launch version, the current version, and up to 8 additional source versions (`_TREE_LIMIT = 10`, `_ROLLBACK_LIMIT = 8`), sharing immutable file `bytes` for unchanged files. Check `status.rollback_depth` and `status.retained_versions` in `/server_info`; if an older digest has been evicted, re-submit the desired files or restart on the launch digest.

## Automatic CUDA graph reuse

Set `SGLANG_LIVE_UPDATE_CUDA_GRAPH=1` before starting the live-update server.
Use the usual `/live_update` prepare/commit requests with complete changed files.
The client does not supply CUDA handles, a swap mapping, or a forced graph action.

Prepare and Commit independently scan the source tree. The built-in planner
can reuse the last preview's static dependency index only when the entire
candidate digest matches. It still recomputes the plan with fresh process
records after quiescence. `seconds.recheck_records` and `seconds.recheck_plan`
separate these costs from graph validation and installation. The overall
`seconds.commit` includes these stages; do not add them to the total.

- **Triton MoE:** only body edits to the supported local JIT entry points qualify.
  For a single MoE kernel file in a forward update, Prepare asks each rank
  to compile recorded specializations in the background using argument types
  and constants, without launching the candidate or closing admission.
  `seconds.graph_warmup` is part of Prepare and includes rank polling
  (20 ms backoff doubling up to 200 ms). While compilation is pending, an
  idle scheduler without an idle sleeper yields between request polls.
  `worker_cpu_ms` counts only the warmup thread's CPU time, excluding
  subprocesses and waits.
  Commit rechecks the transaction, source bytes and active bindings. A miss
  or recoverable compilation failure uses the normal cold probe path.
  Warmup never substitutes for coverage, canary or replay checks.
  The adapter checks the host code, launch configurations, and captured
  specializations using private input buffers. This is not general FP8 support.
  The `Triton MoE graph probes` log separates scanning, sample setup,
  candidate eager dispatch and other checks. `target_eager_ms` includes
  lazy compilation or cache lookup and host dispatch. It does not measure
  isolated compiler or GPU execution time.
- **CUDA JIT:** the local `route_warp` policy requires compatible build manifests
  and complete probe coverage, including both expert IDs and routing weights.
  Both local JIT policies capture the old and new launches once per scratch
  sample. The canary repoints the old probe and compares its replay with
  the new eager output. Neither the probe nor its verdict is reused across
  samples, commits, or rollbacks.
- **Post-logits:** the full-vocabulary branch of `LogitsProcessor.forward` records
  an empty node after `_get_logits` during the original capture. Up to four
  consecutive in-place scalar calls (`mul_`, `add_`, `sub_`, `div_`,
  `clamp_min_`, `clamp_max_`) immediately before or after the marker can
  replace that node. For example, `logits.add_(1)` followed by
  `logits.div_(4)` preserves both launches in order. Operands must be finite
  numeric literals in [-65504, 65504] and divisors must be nonzero.
  The rest of the file must match at the AST level. Replay is checked against
  the **new** eager operations. A subsequent edit can replace a previously
  installed chain when the recorded site still owns all its nodes. A fresh
  capture with existing operations outside the marker is not equivalent and
  requires recapture. Arbitrary forward edits and collectives are not covered.
- **Automatic forward outputs:** during graph construction the stage recorder
  observes single-exit `forward`, `forward_cuda` and `forward_native` methods
  under `srt/models/` and `srt/layers/`. It keys each output slot by source
  path and qualified method name, including repeated calls across layers.
  No decorator or per-model mapping is needed. For example, given a final
  `y = self.proj(x)` followed by `return y`, insert `y.mul_(0.5)` between
  those statements. The same scalar restrictions as above apply. The method
  must be undecorated, the producer unchanged, and the output a nonempty
  contiguous 2-D CUDA tensor (FP16, BF16 or FP32). Use only mutable local
  activations, not weights or persistent state.
  Missing observations, nested manual recordings, unsupported edges, changes
  outside the supported chains, or failed replay checks prevent mapping.
  The slot is an `OpSwap` after the producer, not a `RegionSwap` of its body.
- **Inside a decoder:** insert a scalar chain immediately after a direct,
  top-level `x = self.<member>.prepare(x, batch, ...)`. Both positional
  arguments must be local names. Unchanged keyword arguments (including
  `**kwargs`) are supported. The producer must be `StageBoundary.prepare`;
  the member name is not prescribed. The recorder matches its return to
  the caller's instruction position, then keys the slot by method and member
  so inserting lines earlier in the method does not shift the mapping.
  A tuple return from the decoder is fine; the prepared activation itself
  must be a supported tensor.

  For example, the same update can add `x.mul_(0.875)` after attention input
  preparation and `x.mul_(0.75)` after FFN input preparation. The attention
  backend, MLP and communication nodes are not replaced. Each changed member
  must have exactly one direct call in the method and one recorded slot per
  invocation on each graph. Missing source positions, ambiguous sites,
  removed chains or a failed check at **any** changed site cause fallback
  for the whole update. This is not arbitrary region discovery.
- **Automatic terminal regions:** a single-exit method ending in
  `y = x.neg(); return y` can change to `y = x.tanh(); y.neg_(); return y`
  without a decorator. The recorder observes the native tensor call and the
  method return during capture. The first operation must allocate a separate
  output; up to three further operations may modify that output in place.
  Supported methods are `neg`, `abs`, `tanh`, and `sigmoid` (with `_` for
  subsequent operations). The tensors must have the same supported 2-D layout
  and disjoint storage. The input and output variable names and all other
  statements must stay unchanged.

  A `RegionSwap` writes to the original output buffer and uses
  `REINSTANTIATE` even when the kernel count changes. The canary compares
  replay against the **new** eager chain, not the old computation. Adding
  the first allocating operation to a method without such a captured region
  requires a full capture. Unrecognized bytecode, missing sites, branching,
  unsupported launches or a failed canary also require recapture.
- **Consecutive allocations:** for `a = x.neg(); b = a.abs(); y = b.neg();
  return y`, each next receiver closes the preceding region. Capture identifies
  the links by distance from the return. One update can change the first and
  last chains, including their in-place operations, without changing `b`.
  All links must keep the same input and output names and their recorded
  invocation counts. Adjacent buffers must match and node sets must be
  disjoint. A new allocation boundary requires a new capture.
- **Multiple methods per file:** the mapper groups eligible forward methods
  by source path and checks the rest of the module, including signatures,
  before matching their bodies independently. For example, a return slot in
  attention and a prepared FFN activation in the decoder can change together.
  A single uncovered edit invalidates the group. Existing restrictions on
  mixing different swap types still apply.
- **Inside a forward, with two tensor inputs:** given consecutive top-level
  statements `gate = x.sigmoid(); mid = gate.mul(x); y = mid.neg()`, the
  middle computation can change to `mid = gate.add(x); mid.tanh_()`.
  The original `sigmoid` and `neg` calls remain in the graph. They expose
  `x` and `mid` at capture time, while the binary call exposes `gate`.
  Variable names are arbitrary but the operands must remain in this order.
  The binary method must be `add`, `sub`, or `mul`, followed by at most
  three supported in-place unary methods. The producer must remain unchanged.
  Only one such gate per method is recognized. Broadcasting, aliased inputs
  or missing calls prevent reuse.
- **Adjacent gate and output:** if `y = mid.neg(); return y` is also a
  recorded terminal region, the same edit can replace it with
  `y = mid.abs(); y.neg_(); return y` while changing the gate above.
  Each gate must write exactly the buffer its paired terminal region reads.
  The two chains must own disjoint nodes, and both must pass their own
  replay checks. Changes elsewhere in the method still require recapture.
  A change in the number of recorded calls invalidates the plan even if
  the remaining tensors have the same layouts.
- **A forward region and a local JIT edit:** a verified `RegionSwap` and
  `KernelSwap` can share one `REINSTANTIATE` transaction. The adapter must
  identify the changed sources and verify every captured specialization
  with an unchanged launcher. The planner rejects overlapping sources or
  nodes, and apply rechecks live nodes and launches before installing the
  edited clones. Only input dependencies of repointed kernels may be
  serialized. Additional op swaps, independent topology edits, private
  dispatch switches, and schedule-only regions require a separate update
  or full recapture.
- **Retaining an existing CUDA attention backend:** a standalone edit of
  `build_attention_backends` can use `keep` when the factory is unchanged
  after normalizing unused local literals and simple string guards on the
  current CUDA device. Each rank must already have a supported non-draft
  FlashAttention decode backend. The receipt pins that backend, its runner,
  pools and decode metadata. Swap and undo verify the same owners, addresses
  and layouts. This does not migrate buffers or replace an implementation.
  Changed dispatch, workspace allocation, unknown calls or a missing proof
  require recapture. A stale lease during a transaction aborts the swap.

When edits are combined, all affected code must be covered on every rank.
Inspect `graph_action` and `seconds` in the reply: `patch` or `reinstantiate`
with `graph_apply` and no `graph_recapture` indicates reuse. A successful
commit alone does not establish reuse. A failed probe or missing mapping can
still result in a successful full recapture. Verify rollback using the original
source digest and output values; unchanged greedy tokens alone cannot detect
a positive rescaling of logits.

