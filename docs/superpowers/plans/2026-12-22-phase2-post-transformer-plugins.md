# Farabi Phase 2 — Post-Transformer Core Plugins & Equal-Budget Scratch Comparisons Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and register Farabi's first wave of genuinely non-Transformer, dual-mode core plugins (`causal_conv`, `sliding_attn`, `gated_deltanet`, `sparse_topk`, `moe_routed`, `damped_loop`, `adaptive_halt`, `halt_uncertainty_head`, `slot_working_memory`), wire `aux_loss` and plugin-owned memory estimation into `farabi.core`, and run reproducible equal-budget scratch comparisons against `micro-transformer-baseline.yaml` on `8gb-laptop`.

**Architecture:** Every new plugin implements the existing dual-mode `farabi.core.contracts` interface (`forward(x, state, ctx) -> (Tensor, NodeState)` with `state=None` parallel training and `CoreState` cached incremental decode), registers static metadata and an optional `estimator` callable on `REGISTRY`, and stays pure stdlib + PyTorch (zero `transformers`/`bitsandbytes` imports). `farabi.bench.scratch_compare` runs declarative `GraphSpec` YAMLs side by side under equal step/wall-clock budgets and logs `distinct_params`, `active_per_token`, `val_loss`, VRAM, throughput, and kernel backend provenance.

**Tech Stack:** Python 3.12 (`uv`), PyTorch 2.15.0+cu134, PyYAML, NumPy, pytest. Pure PyTorch reference kernels for `causal_conv` and `gated_deltanet` (explicitly labeled `"torch-fallback"` when `causal_conv1d`/`fla` are absent).

**Spec:** [2026-12-21-farabi-modular-core-design.md](../specs/2026-12-21-farabi-modular-core-design.md) (§5.2, §5.3, §5.5, §5.6.5, §6 Phase 2)

**Baseline commit:** `b1033bf` on `main` (PR #1 merged; Greptile v6 `5/5`).

**Scope note:** This is Plan 2 of 4. Follow-on plans cover:
- Plan 3: Donor transplant adapter (`LlamaForCausalLM`), logit-parity gate, and offline activation-cached block-local distillation.
- Plan 4: `ml_workflow` suite on separate `ml_bwrap` sandbox profile, minimal graph-agnostic local agent loop, and `farabi export`.

---

## Global Constraints

- `src/farabi/core/`, `src/farabi/plugins/`, `src/farabi/profiles/`, `src/farabi/train/`, and `src/farabi/bench/` MUST NOT import `transformers` or `bitsandbytes` (enforced by `tests/core/test_isolation.py` extended to cover `plugins/` and `bench/`).
- `src/farabi/eval/sandbox/tools.py` and `tests/eval/sandbox/test_tools.py` MUST remain untouched.
- Dual-mode contract from day 1: every mixer, channel, memory, and depth plugin supports `state=None` (full-sequence parallel training with autograd) AND cached incremental decode (`CoreState`), tested for numerical parity (`atol`/`rtol` appropriate to `fp32`).
- Every new plugin registered on `REGISTRY` MUST provide exact `state_scaling` (`"none"`, `"O(1)"`, `"O(W)"`, `"O(T)"`), accurate `supported_precisions`, explicit `kernel_reqs` where applicable, AND an exact config-based memory estimator (`estimator` callable on `PluginRegistry`) so `validate_graph_with_estimate` never silently reports `0.0 MiB` or falsely requires manual hints on built-ins.
- Pure-PyTorch fallback kernels (`causal_conv`, `gated_deltanet`) MUST accurately report `"torch-fallback"` in provenance/metadata when optional compiled kernels (`causal_conv1d`, `fla`) are absent.
- Every scratch training run enforces `validate_graph_with_estimate()` + `run_preflight_smoke()` before entering the loop, rejects non-finite loss with `FloatingPointError`, and emits RFC-8259 strict JSONL events (`allow_nan=False`).
- `aux_loss` values emitted by `moe_routed` or `adaptive_halt` must be added to training loss with explicit configurable weight (`aux_loss_weight`) and logged in `step_metrics`.
- No hidden precision/placement defaults anywhere in new `configs/graphs/*.yaml` files; every node declares `precision` and `placement` explicitly.
- Single GPU jobs >6 h require explicit owner approval; Plan 2 smoke/comparison runs stay well under 10 minutes total.

## Review Focus

1. **Full-sequence vs. chunked/single-token incremental decode drift in stateful non-attention plugins** — `causal_conv` ring buffers, `sliding_attn` sink+window eviction, `gated_deltanet` recurrent matrix updates, and `slot_working_memory` reads/writes must all match parallel full-sequence outputs across arbitrary chunk splits (pinned in Tasks 2, 3, and 6).
2. **Repeated stateful node cache collision inside `damped_loop` and `adaptive_halt`** — looping a window containing `softmax_attn` or `gated_deltanet` `K` times must honor `cache_policy` (`"first"`, `"last"`, `"per_loop"`) with collision-free state keys rather than double-appending the same position `K` times (pinned in Task 5).
3. **MoE `aux_loss` or adaptive-halt ponder loss silently dropped during training** — `ModularModel` must expose collected `aux_losses` without mutating `state=None` training calls, and `train_graph_scratch` must backprop `loss + aux_loss_weight * aux_total` cleanly (pinned in Tasks 1, 4, and 5).
4. **Inaccurate memory estimates for `O(1)` / `O(W)` / MoE / looped plugins** — `validate_graph_with_estimate` must estimate recurrent matrix state (`O(1)`), ring buffer (`O(W)`), and ALL distinct expert weights (not just active top-`k`!) so an 8 GB VRAM budget cannot be bypassed by declaring sparse routing (pinned in Tasks 1–6).
5. **Unfair / apples-to-oranges benchmark comparisons** — `farabi bench scratch` must record both `distinct_params` AND `active_per_token` params, `kernel_backends`, `wall_seconds`, `monotonic_seconds`, `peak_vram_mib`, `tokens_per_s`, and `val_loss` on the exact same corpus/split/seed and equal step/time budget (pinned in Tasks 7 and 8).

---

## File Structure

- Modify: `src/farabi/core/registry.py` — add optional `estimator` callable to `PluginRegistry.register()` + `get_estimator(kind, name)` helper.
- Modify: `src/farabi/core/graph.py` — delegate `_infer_builtin_hints()` to `registry.get_estimator()` first (keeping existing fallback safety); expose `aux_losses` dict on `ModularModel` (via `outputs` or `last_aux_losses`); reject `encoder/byte` `max_seq_len` mismatch consistently.
- Modify: `src/farabi/plugins/encoders/byte.py` — reject `embed_scale <= 0` and `bool` args (Phase 1 minor cleanup).
- Modify: `src/farabi/train/scratch.py` — add `aux_loss_weight: float = 0.01` to `ScratchConfig`, include collected `aux_losses` in total loss, record `aux_loss` in `step_metrics`, include `kernel_backends` in `ScratchResult` and card notes.
- Modify: `src/farabi/cli.py` — add `farabi plugins list` (JSON dump of `REGISTRY.describe()`) and `farabi bench scratch`.
- Create: `src/farabi/plugins/mixers/causal_conv.py` — `CausalConv1dMixer` (`O(W)` ring buffer).
- Create: `src/farabi/plugins/mixers/sliding_attn.py` — `SlidingWindowAttention` (`O(W)` KV ring buffer + optional sink tokens).
- Create: `src/farabi/plugins/mixers/gated_deltanet.py` — `GatedDeltaNetMixer` (`O(1)` recurrent matrix state + optional short conv, pure-PyTorch fallback).
- Create: `src/farabi/plugins/channels/sparse_topk.py` — `SparseTopKMLP` (active top-`k` magnitude masking).
- Create: `src/farabi/plugins/channels/moe_routed.py` — `MoERoutedMLP` (top-`k` router + load-balance `aux_loss`).
- Create: `src/farabi/plugins/depth/damped_loop.py` — `DampedLoopSchedule` (`cache_policy: first|last|per_loop`, damping factor).
- Create: `src/farabi/plugins/depth/adaptive_halt.py` — `AdaptiveHaltSchedule` (ponder/entropy-gated dynamic loops up to `max_loops`).
- Create: `src/farabi/plugins/readouts/halt_head.py` — `HaltUncertaintyReadout` (halt logits + entropy/margin).
- Create: `src/farabi/plugins/memory/__init__.py` & `src/farabi/plugins/memory/slot_memory.py` — `SlotWorkingMemory` (gated write + cross-attention read).
- Modify: `src/farabi/plugins/__init__.py` — register all new plugins + estimators idempotently in `register_builtin_plugins()`.
- Create: `configs/graphs/micro-hybrid-deltanet.yaml`, `configs/graphs/micro-looped-transformer.yaml`, `configs/graphs/micro-moe-sparse.yaml`, `configs/graphs/micro-memory-augmented.yaml`.
- Create: `src/farabi/bench/__init__.py` & `src/farabi/bench/scratch_compare.py` — equal-budget multi-graph scratch comparison runner.
- Create tests: `tests/plugins/test_mixers_non_attn.py`, `tests/plugins/test_channels_sparse_moe.py`, `tests/plugins/test_depth_loops_and_halt.py`, `tests/plugins/test_slot_memory.py`, `tests/bench/test_scratch_compare.py`.
- Modify tests: `tests/core/test_isolation.py`, `tests/core/test_registry.py`, `tests/core/test_graph_and_parity.py`, `tests/plugins/test_transformer_baseline.py`, `tests/train/test_smoke_and_scratch.py`, `tests/test_cli_graph.py`.
- Create experiment cards (Task 8): `experiments/phase2-scratch-baseline/card.yaml`, `experiments/phase2-scratch-hybrid-deltanet/card.yaml`, `experiments/phase2-scratch-looped/card.yaml`, `experiments/phase2-scratch-moe/card.yaml`, `experiments/phase2-scratch-memory/card.yaml`.

---

## Tasks

### Task 1: Plugin-owned memory estimators, `aux_loss` plumbing, `ByteEncoder` validation, and `farabi plugins list`

**Files:**
- Modify: `src/farabi/core/registry.py`
- Modify: `src/farabi/core/graph.py`
- Modify: `src/farabi/plugins/encoders/byte.py`
- Modify: `src/farabi/plugins/__init__.py`
- Modify: `src/farabi/train/scratch.py`
- Modify: `src/farabi/cli.py`
- Modify: `tests/core/test_isolation.py`, `tests/core/test_registry.py`, `tests/core/test_graph_and_parity.py`, `tests/train/test_smoke_and_scratch.py`, `tests/test_cli_graph.py`

**Interfaces:**
- Produces:
  - `NodeEstimate = tuple[float, float]` representing `(param_and_buffer_count, fixed_or_per_token_state_bytes)` — OR explicit dataclass `NodeMemoryHint(param_count: float, state_bytes_per_token: float = 0.0, fixed_state_bytes: float = 0.0)` in `src/farabi/core/registry.py` (cleanest, avoids conflating `O(1)` fixed recurrent state with `O(T)` per-token KV state!).
  - `PluginRegistry.register(meta: PluginMeta, factory: Callable, *, estimator: Callable[[Mapping[str, Any], str], NodeMemoryHint] | None = None)`
  - `PluginRegistry.get_estimator(kind: str, name: str) -> Callable[[Mapping[str, Any], str], NodeMemoryHint] | None`
  - `ModularModel.last_aux_losses: dict[str, Tensor]` populated on every `forward()` call (empty dict when no plugin emits `aux_loss`).
  - `ScratchConfig.aux_loss_weight: float = 0.01`, `ScratchResult.kernel_backends: dict[str, str]`.
  - CLI command `farabi plugins list` printing JSON array from `REGISTRY.describe()`.

- [ ] **Step 1: Write failing tests**
  - Extend `tests/core/test_isolation.py` to scan `src/farabi/plugins/` and `src/farabi/bench/` (if present) alongside `src/farabi/core/` for zero `transformers`/`bitsandbytes` imports.
  - In `tests/core/test_registry.py`: register a custom plugin with `estimator=` returning `NodeMemoryHint(param_count=1024, fixed_state_bytes=4096)` and verify `get_estimator()` returns it; verify `describe()` remains JSON-serializable.
  - In `tests/core/test_graph_and_parity.py`: verify a custom CUDA plugin registered with `estimator=` validates cleanly with `fixed_state_bytes` reflected in `estimate.state_mib` (even when `state_bytes_per_token == 0`!), and verify `validate_graph_with_estimate` rejects unknown plugins lacking both manual hints and a registered `estimator`.
  - In `tests/plugins/test_transformer_baseline.py`: assert `ByteEncoder(embed_scale=0.0)`, `ByteEncoder(embed_scale=-1.0)`, and `ByteEncoder(init_std=True)` raise `ValueError`.
  - In `tests/train/test_smoke_and_scratch.py`: verify `train_graph_scratch` adds `aux_loss_weight * aux_total` into backward loss when a plugin populates `last_aux_losses` and logs `"aux_loss"` in `step_metrics`.
  - In `tests/test_cli_graph.py`: verify `farabi plugins list` exits `0` with valid JSON containing `"softmax_attn"` and `"byte"`.

- [ ] **Step 2: Run tests to verify failure**
  Run: `uv run pytest tests/core/test_isolation.py tests/core/test_registry.py tests/core/test_graph_and_parity.py tests/test_cli_graph.py -v`
  Expected: FAIL on missing `NodeMemoryHint` / `get_estimator` / `plugins` CLI command.

- [ ] **Step 3: Implement minimal changes**
  - Define `NodeMemoryHint` and optional `estimator` arg on `PluginRegistry.register` + `get_estimator`.
  - In `src/farabi/core/graph.py`: check `registry.get_estimator(node.kind, node.plugin)` in `_build_estimator_nodes` (passing `fixed_state_bytes` into `estimated_bytes["state"]` if no override, or combining cleanly with `state_bytes_per_token * profile.target_context` so `O(1)` fixed state is NEVER multiplied by `target_context`!). Keep existing built-in estimators moved cleanly into `src/farabi/plugins/__init__.py` as registered `estimator=` functions (preserving exact numerical parity with Phase 1!).
  - In `ModularModel.forward`: expose `self.last_aux_losses: dict[str, Tensor]` (collect from `active_state.aux_losses` or optional `last_aux_loss` attribute on channel/depth modules when `state=None` during training!).
  - Tighten `ByteEncoder` validation (`isinstance(..., bool)` and `embed_scale <= 0`).
  - Add `aux_loss_weight` + `kernel_backends` to `train/scratch.py`.
  - Add `farabi plugins list` to `src/farabi/cli.py`.

- [ ] **Step 4: Run tests to verify pass**
  Run: `uv run pytest tests/core/ tests/plugins/ tests/profiles/ tests/train/ tests/test_cli_graph.py -m "not gpu" -q`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add src/farabi/core/ src/farabi/plugins/ src/farabi/train/ src/farabi/cli.py tests/
  git commit -m "feat(core,cli): add plugin-owned NodeMemoryHint estimators, aux_loss plumbing, and farabi plugins list"
  ```

---

### Task 2: Non-attention sequence mixers — `causal_conv` and `sliding_attn`

**Files:**
- Create: `src/farabi/plugins/mixers/causal_conv.py`
- Create: `src/farabi/plugins/mixers/sliding_attn.py`
- Modify: `src/farabi/plugins/__init__.py`
- Create: `tests/plugins/test_mixers_non_attn.py`

**Interfaces:**
- Produces (registered on `REGISTRY` with `estimator=`):
  - `mixer/causal_conv`: `CausalConv1dMixer(d_model: int, kernel_size: int = 4, expansion: int = 2, bias: bool = True)` — pre-norm gated depthwise causal conv1d (`in_proj` -> SiLU gate + depthwise conv -> `out_proj` + residual); `state_scaling="O(W)"`; `kernel_reqs=("causal_conv1d",)` optional fallback; `state` holds ring buffer `(B, inner_dim, kernel_size - 1)`.
  - `mixer/sliding_attn`: `SlidingWindowAttention(d_model: int, n_heads: int, n_kv_heads: int | None = None, window_size: int = 128, sink_tokens: int = 4, bias: bool = True)` — pre-norm causal GQA attention keeping `sink_tokens` initial KV entries plus the last `window_size` KV entries (`state_scaling="O(W)"`); exact `O(W)` cache size `(sink_tokens + window_size)`.

- [ ] **Step 1: Write failing tests in `tests/plugins/test_mixers_non_attn.py`**
  - `test_causal_conv_full_vs_incremental_and_chunked_parity`: `(2, 17, 32)`, `kernel_size=4`; compare `state=None` full sequence against prefill(5) + chunk(4) + 8 single-token steps (`atol=1e-5, rtol=1e-5`).
  - `test_causal_conv_backward_finite_grads`: `state=None` loss backward yields finite non-zero grads on all parameters.
  - `test_sliding_attn_evicts_middle_and_keeps_sinks_plus_window`: `window_size=6, sink_tokens=2`, 20 tokens; cached `k.size(2) <= 8` after every step, AND matches full-sequence masked attention (exact same sink + window mask!) `atol=1e-5, rtol=1e-5`.
  - `test_sliding_attn_estimator_scales_o_w_not_o_t`: `validate_graph_with_estimate` on `target_context=8192` vs `16384` reports identical `state_mib` capped at `sink_tokens + window_size`.

- [ ] **Step 2: Run tests to verify failure**
  Run: `uv run pytest tests/plugins/test_mixers_non_attn.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `causal_conv.py`, `sliding_attn.py`, estimators, and register in `plugins/__init__.py`**
  - `causal_conv.py`: left-pad `(kernel_size - 1)` zeros when `state is None`; prepend carried buffer when `state is not None` and slice last `(kernel_size - 1)` inputs as `next_state`.
  - `sliding_attn.py`: store `(k_sink, v_sink, k_win, v_win)` or `(k, v, seen_count)` cleanly keeping initial `sink_tokens` unchanged and rolling last `window_size` tokens. Ensure full-sequence mask attends to `j < sink_tokens or (i - j < window_size and j <= i)`.

- [ ] **Step 4: Run tests to verify pass**
  Run: `uv run pytest tests/plugins/test_mixers_non_attn.py tests/core/test_isolation.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add src/farabi/plugins/mixers/causal_conv.py src/farabi/plugins/mixers/sliding_attn.py src/farabi/plugins/__init__.py tests/plugins/test_mixers_non_attn.py
  git commit -m "feat(plugins): add dual-mode causal_conv and sliding_attn (O(W)) sequence mixers"
  ```

---

### Task 3: Recurrent linear sequence mixer — `gated_deltanet`

**Files:**
- Create: `src/farabi/plugins/mixers/gated_deltanet.py`
- Modify: `src/farabi/plugins/__init__.py`
- Modify: `tests/plugins/test_mixers_non_attn.py`

**Interfaces:**
- Produces (registered on `REGISTRY` with `estimator=`):
  - `mixer/gated_deltanet`: `GatedDeltaNetMixer(d_model: int, n_heads: int = 4, head_dim: int | None = None, bias: bool = False)` — pre-norm gated delta-rule linear attention with fixed `O(1)` recurrent state tensor `(B, n_heads, d_h, d_h)` (held in `fp32` for numerical stability, matching Qwen3.5 findings in `docs/scout/donor.md`!). Uses pure-PyTorch sequential delta-rule recurrence with attribute `backend = "torch-fallback"`, `kernel_reqs=("flash-linear-attention",)`.
  - Update formula per step `t` (per head, `k_t` L2-normalized):
    - `S = alpha_t * S` (learned forget gate `alpha_t = sigmoid(g_t)` in `(0, 1)`)
    - `v_pred = S^T @ k_t` (i.e. `(k_t.unsqueeze(-2) @ S).squeeze(-2)`)
    - `S = S + beta_t * outer(k_t, v_t - v_pred)` (learned write gate `beta_t = sigmoid(b_t)`)
    - `y_t = S^T @ q_t`
  - Estimator returns exact `param_count` + `fixed_state_bytes = n_heads * head_dim * head_dim * 4.0` (`fp32` state, `state_bytes_per_token=0.0`!).

- [ ] **Step 1: Write failing tests in `tests/plugins/test_mixers_non_attn.py`**
  - `test_gated_deltanet_full_vs_incremental_parity`: `(2, 16, 64)`, `n_heads=4`; compare `state=None` full sequence against prefill(6) + chunk(4) + 6 single-token steps (`atol=1e-4, rtol=1e-4`).
  - `test_gated_deltanet_state_shape_is_constant_with_sequence_length`: verify `state.shape == (2, 4, 16, 16)` after 5 tokens AND after 40 tokens (`O(1)`!), dtype `torch.float32`.
  - `test_gated_deltanet_backward_finite_grads_and_backend_label`: finite non-zero grads on `qkv`, `g`, `b`, `o_proj`, and `mixer.backend == "torch-fallback"`.
  - `test_gated_deltanet_estimator_fixed_o1_state`: `state_mib` is identical at `target_context=8192` and `target_context=32768`.

- [ ] **Step 2: Run tests to verify failure**
  Run: `uv run pytest tests/plugins/test_mixers_non_attn.py -k gated_deltanet -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `gated_deltanet.py` and register in `plugins/__init__.py`**
  - Normalize `q_t` and `k_t` with `F.normalize(..., eps=1e-6)` to prevent exploding recurrent state over long sequences.
  - Perform state recurrence in `fp32` and cast `y` back to `x.dtype` before `out_proj` + residual.

- [ ] **Step 4: Run tests to verify pass**
  Run: `uv run pytest tests/plugins/test_mixers_non_attn.py tests/core/test_isolation.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add src/farabi/plugins/mixers/gated_deltanet.py src/farabi/plugins/__init__.py tests/plugins/test_mixers_non_attn.py
  git commit -m "feat(plugins): add pure-PyTorch dual-mode gated_deltanet (O(1) fp32 state) mixer"
  ```

---

### Task 4: Sparse & routed channel mixers — `sparse_topk` and `moe_routed`

**Files:**
- Create: `src/farabi/plugins/channels/sparse_topk.py`
- Create: `src/farabi/plugins/channels/moe_routed.py`
- Modify: `src/farabi/plugins/__init__.py`
- Create: `tests/plugins/test_channels_sparse_moe.py`

**Interfaces:**
- Produces (registered on `REGISTRY` with `estimator=`):
  - `channel/sparse_topk`: `SparseTopKMLP(d_model: int, expansion: int = 4, active_fraction: float = 0.25)` — pre-norm residual ReLU MLP keeping only the top-`k` neurons per token by activation magnitude (`k = max(1, int(round(hidden * active_fraction)))`); exposes `last_sparsity: float`; `state_scaling="none"`.
  - `channel/moe_routed`: `MoERoutedMLP(d_model: int, n_experts: int = 4, top_k: int = 2, expert_expansion: int = 2, activation: Literal["gelu", "swiglu"] = "swiglu")` — pre-norm residual MoE with linear router, softmax-over-top-`k` weights, Switch-style load-balance auxiliary loss (`n_experts * sum(importance * load)`) saved in `self.last_aux_loss` (and returned cleanly through `ModularModel.last_aux_losses`!). `estimator=` counts **ALL** `n_experts` weights (never just active `top_k`) so 8 GB VRAM validation stays honest!

- [ ] **Step 1: Write failing tests in `tests/plugins/test_channels_sparse_moe.py`**
  - `test_sparse_topk_enforces_active_fraction_and_backward`: verify exact fraction of non-zero intermediate activations `<= active_fraction` and finite grads.
  - `test_moe_routed_shapes_aux_loss_and_backward`: `(2, 8, 32)`, `n_experts=4, top_k=2`; verify output shape `(2, 8, 32)`, `last_aux_loss` scalar `>= 0` and finite, and gradients flow through BOTH router and selected experts.
  - `test_moe_estimator_counts_all_experts_not_only_topk`: estimator for `n_experts=4, top_k=1` matches actual `sum(p.numel() for p in moe.parameters())` exactly.
  - `test_moe_validates_top_k_bounds`: `top_k > n_experts` or `top_k <= 0` raises `ValueError`.

- [ ] **Step 2: Run tests to verify failure**
  Run: `uv run pytest tests/plugins/test_channels_sparse_moe.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `sparse_topk.py`, `moe_routed.py`, estimators, and register in `plugins/__init__.py`**
  - Use deterministic `torch.topk` dispatch in pure PyTorch (zero custom CUDA deps) with exact shape & grad handling even when an expert receives 0 tokens in a small batch.

- [ ] **Step 4: Run tests to verify pass**
  Run: `uv run pytest tests/plugins/test_channels_sparse_moe.py tests/core/test_isolation.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add src/farabi/plugins/channels/sparse_topk.py src/farabi/plugins/channels/moe_routed.py src/farabi/plugins/__init__.py tests/plugins/test_channels_sparse_moe.py
  git commit -m "feat(plugins): add dual-mode sparse_topk and moe_routed channel mixers with load-balance aux_loss"
  ```

---

### Task 5: Non-sequential depth schedules (`damped_loop`, `adaptive_halt`) & `halt_uncertainty_head`

**Files:**
- Create: `src/farabi/plugins/depth/damped_loop.py`
- Create: `src/farabi/plugins/depth/adaptive_halt.py`
- Create: `src/farabi/plugins/readouts/halt_head.py`
- Modify: `src/farabi/plugins/__init__.py`
- Create: `tests/plugins/test_depth_loops_and_halt.py`

**Interfaces:**
- Produces (registered on `REGISTRY` with `estimator=`):
  - `depth/damped_loop`: `DampedLoopSchedule(steps: Sequence[str], loops: int = 2, damping: float = 0.5, cache_policy: Literal["first", "last", "per_loop"] = "per_loop")` — executes `steps` `loops` times with damped residual update `x = x_in + damping * (x_out - x_in)` on loops `>= 1` (or uniform damping configurable). Cache policies for stateful nodes during `mode="decode"`:
    - `"per_loop"`: unique state key `f"loop{loop_idx}:step{step_idx}:{node_id}"` per loop iteration — exact full-vs-incremental parity!
    - `"first"`: only loop `0` updates the cached KV/recurrent state; loops `>= 1` run read-only against loop `0`'s state snapshot (`detach()` copy or non-mutating call).
    - `"last"`: loops `< loops - 1` run read-only without persisting; only the final loop commits its updated state.
  - `readout/halt_head`: `HaltUncertaintyReadout(d_model: int)` — maps `(B, T, D)` -> `{"halt_logits": (B, T, 1), "halt_prob": (B, T, 1)}` via `LayerNorm -> Linear(d_model, 1)` + `sigmoid`.
  - `depth/adaptive_halt`: `AdaptiveHaltSchedule(steps: Sequence[str], d_model: int, max_loops: int = 4, halt_threshold: float = 0.5, ponder_weight: float = 0.01)` — applies a learned per-iteration `halt_gate` (`Linear(d_model, 1)` -> `sigmoid`) over `steps` up to `max_loops`; accumulates weighted residual output (ACT-style soft weighting during `state=None` training with ponder cost saved to `self.last_aux_loss`, and early-exit stopping at `halt_prob >= halt_threshold` during `mode="decode"` with `self.last_mean_loops: float`!). Uses `per_loop` occurrence keys so KV/recurrent state never collides.

- [ ] **Step 1: Write failing tests in `tests/plugins/test_depth_loops_and_halt.py`**
  - `test_damped_loop_per_loop_full_vs_incremental_parity`: `steps=["attn_0", "mlp_0"]`, `loops=3`, `damping=0.5`, `cache_policy="per_loop"`; compare full sequence (`state=None`) vs. prefill(4) + 5 incremental tokens (`atol=1e-5, rtol=1e-5`), verify no key collision in `CoreState`.
  - `test_damped_loop_first_and_last_cache_policies_store_one_slot_per_node`: verify `CoreState` stores exact single-loop state length for `"first"` and `"last"` (matching `seq_len`, not `loops * seq_len`).
  - `test_adaptive_halt_emits_ponder_aux_loss_and_respects_max_loops`: verify `last_aux_loss` finite + `> 0`, grads flow to `halt_gate`, and `last_mean_loops` satisfies `1.0 <= last_mean_loops <= max_loops`.
  - `test_halt_uncertainty_readout_shapes_and_bounds`: `halt_prob` in `(0, 1)`, shape `(B, T, 1)`.

- [ ] **Step 2: Run tests to verify failure**
  Run: `uv run pytest tests/plugins/test_depth_loops_and_halt.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `damped_loop.py`, `adaptive_halt.py`, `halt_head.py`, and register in `plugins/__init__.py`**
  - Keep `count_params()` accurate in `GraphSpec`/`ModularModel` when `loops > 1` or `max_loops > 1` (update `ModularModel.count_params()` to multiply `steps` active counts by `getattr(self.depth_schedule, "loops", 1)` / `max_loops` as upper bound, documenting distinct vs active).

- [ ] **Step 4: Run tests to verify pass**
  Run: `uv run pytest tests/plugins/test_depth_loops_and_halt.py tests/core/test_graph_and_parity.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add src/farabi/plugins/depth/ src/farabi/plugins/readouts/halt_head.py src/farabi/plugins/__init__.py src/farabi/core/graph.py tests/plugins/test_depth_loops_and_halt.py
  git commit -m "feat(plugins): add damped_loop, adaptive_halt, and halt_uncertainty_head with collision-free cache policies"
  ```

---

### Task 6: Explicit external working memory — `slot_working_memory`

**Files:**
- Create: `src/farabi/plugins/memory/__init__.py`
- Create: `src/farabi/plugins/memory/slot_memory.py`
- Modify: `src/farabi/plugins/__init__.py`
- Create: `tests/plugins/test_slot_memory.py`

**Interfaces:**
- Produces (registered on `REGISTRY` with `estimator=`):
  - `memory/slot_working_memory`: `SlotWorkingMemory(d_model: int, n_slots: int = 16, n_heads: int = 4, bias: bool = False)` — decoupled fixed-size working memory bank `[B, n_slots, d_model]` carried inside `CoreState` (`state_scaling="O(1)"`). For each chunk/step:
    1. **Read:** queries `x` cross-attend over current `mem` (`[B, n_slots, d_model]`), gated residual back into `x`.
    2. **Write:** pooled summary of incoming tokens (mean-pool of chunk or token-wise sequential update for exact incremental parity — **use token-wise gated EMA write** so `full` and `incremental` match identically!) updates `mem` via learned write gate `sigma(W_g [mem, k]) * v`.
  - Estimator returns exact `param_count` + `fixed_state_bytes = n_slots * d_model * elem_bytes` (`state_bytes_per_token=0.0`).

- [ ] **Step 1: Write failing tests in `tests/plugins/test_slot_memory.py`**
  - `test_slot_memory_full_vs_incremental_parity`: `(2, 10, 32)`, `n_slots=8, n_heads=4`; compare `state=None` full sequence against prefill(4) + 6 single-token steps (`atol=1e-5, rtol=1e-5`).
  - `test_slot_memory_state_is_constant_o1_and_differentiable`: `mem.shape == (2, 8, 32)` regardless of sequence length; loss backward produces finite non-zero grads on read and write projections.
  - `test_slot_memory_integrates_into_modular_model`: `GraphSpec` with `memory: {plugin: slot_working_memory, ...}` validates, builds, and passes full-vs-incremental parity.

- [ ] **Step 2: Run tests to verify failure**
  Run: `uv run pytest tests/plugins/test_slot_memory.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `slot_memory.py` and register in `plugins/__init__.py`**

- [ ] **Step 4: Run tests to verify pass**
  Run: `uv run pytest tests/plugins/test_slot_memory.py tests/core/test_isolation.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add src/farabi/plugins/memory/ src/farabi/plugins/__init__.py tests/plugins/test_slot_memory.py
  git commit -m "feat(plugins): add dual-mode slot_working_memory (O(1) read/write bank)"
  ```

---

### Task 7: Post-Transformer graph configs & equal-budget benchmark runner (`farabi bench scratch`)

**Files:**
- Create: `configs/graphs/micro-hybrid-deltanet.yaml`
- Create: `configs/graphs/micro-looped-transformer.yaml`
- Create: `configs/graphs/micro-moe-sparse.yaml`
- Create: `configs/graphs/micro-memory-augmented.yaml`
- Create: `src/farabi/bench/__init__.py`
- Create: `src/farabi/bench/scratch_compare.py`
- Modify: `src/farabi/cli.py`
- Create: `tests/bench/test_scratch_compare.py`

**Interfaces:**
- Produces:
  - 4 validated `GraphSpec` YAMLs targeting `8gb-laptop` (`bf16`/`cuda:0` explicit on every node, matched roughly to `micro-transformer-baseline.yaml`'s ~759K distinct-param micro scale for fast apples-to-apples comparisons).
  - `compare_scratch_graphs(graph_paths: Sequence[Path], *, profile: HardwareProfile, data_path: Path, max_steps: int, max_minutes: float, seq_len: int, batch_size: int, seed: int, device: str, card_dir: Path | None = None, out_path: Path | None = None) -> list[dict]`
  - CLI command `farabi bench scratch --graphs g1.yaml,g2.yaml,... --profile profiles/8gb-laptop.yaml --data <file> --steps <N> --minutes <M> --device <cpu|cuda> [--out reports/<name>.json]` printing a clean JSON comparison table containing: `graph_id`, `distinct_params`, `active_per_token`, `val_loss`, `steps`, `wall_seconds`, `monotonic_seconds`, `peak_vram_mib`, `tokens_per_s`, `kernel_backends`, `hardware`.

- [ ] **Step 1: Write failing tests in `tests/bench/test_scratch_compare.py`**
  - `test_all_shipped_post_transformer_configs_validate_on_8gb_laptop`: loads all 5 `configs/graphs/*.yaml` files, runs `validate_graph_with_estimate(..., 8gb-laptop)`, asserts `errors == []` and `estimate.fits is True` with non-zero `weights_mib`!
  - `test_compare_scratch_graphs_cpu_returns_fair_metrics_table`: runs `micro-transformer-baseline.yaml` and `micro-hybrid-deltanet.yaml` (overridden to `fp32`/`cpu` in `tmp_path` copies) for 3 steps on synthetic bytes, verifies returned rows contain all required metric keys, finite `val_loss`, `kernel_backends`, and optional JSON output file.
  - `test_cli_bench_scratch_runs_end_to_end`: invokes `farabi bench scratch` on 2 tiny CPU graphs and checks exit code `0` and JSON output.

- [ ] **Step 2: Run tests to verify failure**
  Run: `uv run pytest tests/bench/test_scratch_compare.py -v`
  Expected: FAIL (`ModuleNotFoundError` / missing YAMLs).

- [ ] **Step 3: Author the 4 `GraphSpec` YAMLs, `scratch_compare.py`, and CLI subcommand**
  - Match `micro-transformer-baseline.yaml` (`vocab_size: 256, d_model: 128, max_seq_len: 8192`) so differences isolate the **architecture**, not capacity:
    - `micro-hybrid-deltanet.yaml`: 3× `gated_deltanet` + 1× `softmax_attn` (3:1 hybrid!) interleaved with `swiglu` MLPs.
    - `micro-looped-transformer.yaml`: 2 unique (`softmax_attn` + `mlp`) blocks looped `loops: 2` via `damped_loop` (`damping: 0.5, cache_policy: per_loop`) — half the distinct params, equal active depth to 4-layer baseline!
    - `micro-moe-sparse.yaml`: 4× `softmax_attn` interleaved with `moe_routed` (`n_experts: 4, top_k: 2, expert_expansion: 1`).
    - `micro-memory-augmented.yaml`: 4-layer baseline + `slot_working_memory` (`n_slots: 16, n_heads: 4`).

- [ ] **Step 4: Run tests to verify pass**
  Run: `uv run pytest tests/bench/test_scratch_compare.py tests/core/test_isolation.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add configs/graphs/ src/farabi/bench/ src/farabi/cli.py tests/bench/test_scratch_compare.py
  git commit -m "feat(bench): add 4 post-Transformer GraphSpec configs and equal-budget farabi bench scratch runner"
  ```

---

### Task 8: Pre-registered `8gb-laptop` GPU scratch proof (bounded comparison run)

**Files:**
- Create: `experiments/phase2-scratch-baseline/card.yaml`
- Create: `experiments/phase2-scratch-hybrid-deltanet/card.yaml`
- Create: `experiments/phase2-scratch-looped/card.yaml`
- Create: `experiments/phase2-scratch-moe/card.yaml`
- Create: `experiments/phase2-scratch-memory/card.yaml`
- Note: run results are recorded cleanly in a tracked summary artifact `docs/experiments/2026-12-22-phase2-scratch-smoke.md` (with `reports/` remaining untracked/gitignored if preferred).

- [ ] **Step 1: Pre-register all 5 experiment cards before running GPU**
  Each card specifies `track: explore`, `axis` (`baseline` / `A` / `B` / `D`), `rung: micro`, `hypothesis`, `change`, `metric`, `win_margin`, `gpu_budget_hours: 0.1`, `baseline_id: phase2-scratch-baseline`.

- [ ] **Step 2: Run bounded GPU proof on RTX 5070 Laptop GPU (`8gb-laptop`, `gpu_slot` serialized)**
  - Run `farabi bench scratch` on a deterministic local byte slice (e.g., repo's own Python source concatenated into `data/scratch_corpus.txt` — 100% open, zero downloads needed, directly reflecting structured code!) for `max_steps=100`, `seq_len=128`, `batch_size=16`, `seed=0`, `--device cuda` (**note:** pass `--precision fp32` override via temporary `fp32` copies in scratch so AdamW updates don't stall in pure `bf16`, OR explicitly note `fp32` until Plan 3 adds `fp32` master weights / AMP autocast!).
  - Confirm: zero OOM, all 5 runs finish cleanly with finite `val_loss`, VRAM `< 7,500 MiB`, `kernel_backends` clearly flags `"torch-fallback"` for `gated_deltanet`/`causal_conv`.

- [ ] **Step 3: Record results & update summary doc**
  Write `docs/experiments/2026-12-22-phase2-scratch-smoke.md` with the exact measured table (`distinct_params`, `active_per_token`, `val_loss`, `peak_vram_mib`, `tokens_per_s`, `monotonic_seconds`, `kernel_backends`, hardware profile) — explicitly labeled as a **100-step architectural smoke comparison, not a converged scaling law**.

- [ ] **Step 4: Run full non-GPU test suite & verify clean invariants**
  Run: `uv run pytest -m "not gpu" -q` (on host so `bwrap` tests pass too!)
  Expected: All Phase 0, 1, and 2 tests PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add experiments/phase2-scratch-*/card.yaml docs/experiments/2026-12-22-phase2-scratch-smoke.md
  git commit -m "exp(phase2): pre-register and record 100-step equal-budget post-Transformer scratch proof"
  ```

---

## Self-Review Check (Completed)

- **Spec coverage:** Phase 2 of [2026-12-21-farabi-modular-core-design.md](../specs/2026-12-21-farabi-modular-core-design.md) specifies `causal_conv`, `gated_deltanet`/linear attention mixer, `sparse_topk`, `moe_routed`, `damped_loop` (`first`/`last`/`per_loop`), `adaptive_halt`, `slot_working_memory`, `halt_uncertainty_head`, and equal-budget scratch comparisons on `8gb-laptop`. Every single one has a dedicated TDD task, plus `sliding_attn` (`O(W)` sink+window), plugin-owned `NodeMemoryHint` estimators, `aux_loss` plumbing, `farabi plugins list`, and the bounded RTX 5070 proof run.
- **Type consistency:** `NodeMemoryHint`, `PluginRegistry.get_estimator()`, `ModularModel.last_aux_losses`, `ScratchConfig.aux_loss_weight`, `ScratchResult.kernel_backends`, and all registered `(kind, name)` keys match across Tasks 1–8.
- **Review Focus:** All 5 high-risk failure modes (incremental decode drift, loop KV collision, dropped `aux_loss`, sparse/O(1)/O(W) VRAM estimation accuracy, fair benchmark metrics) have explicit tests pinned to their owning tasks.
- **Sandbox invariant:** `src/farabi/eval/sandbox/tools.py` and `tests/eval/sandbox/test_tools.py` remain untouched.
- **Pure-`bf16` AdamW safety:** Task 8 explicitly runs `fp32` copies for AdamW until mixed-precision master weights/AMP land — preventing a repeat of the Phase 1 `bf16` stall bug!
