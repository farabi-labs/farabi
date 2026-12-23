# Phase 3: Donor Transplant Adapter, Logit-Parity Gate & Block-Local Distillation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Populate Farabi's modular `GraphSpec` / `ModularModel` from real `LlamaForCausalLM` and `Qwen2ForCausalLM` open-weights checkpoints (`Qwen/Qwen2.5-0.5B-Instruct` smoke donor, already cached locally), verify strict HF-vs-`ModularModel` logit and incremental-decode parity before any surgery, and distill one replaced donor node offline via disk-cached activations on 8 GB VRAM.

**Architecture:** All Hugging Face / `safetensors` loading stays strictly behind `src/farabi/adapters/`; pure-PyTorch donor-compatible plugins (`token_embed`, `rope_attn`, `rms_swiglu`, `rms_lm_head`, sharing a small `RMSNorm` helper) live under `src/farabi/plugins/` with zero `transformers`/`bitsandbytes` imports. `src/farabi/train/distill.py` decouples activation capture (donor in eval, unloaded after writing disjoint train/val `.pt` caches) from block-local student training (`fp32` master weights + AdamW, fitting comfortably inside the `8gb-laptop` budget).

**Tech Stack:** Python 3.12 (`uv`), PyTorch `2.15.0+cu134`, `safetensors 0.8.0`, `transformers 5.23.0` (isolated to `adapters/`), `pyyaml`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-21-farabi-modular-core-design.md` (§5.1, §5.2, §5.3, §5.5, §6 Phase 3, §8)

## Global Constraints

- Zero imports from `transformers` or `bitsandbytes` inside `src/farabi/{core,plugins,profiles,train,bench}/` (enforced by `tests/core/test_isolation.py`).
- All GPU jobs serialize through `farabi.gpu.queue.gpu_slot` and measure VRAM with `VramMeter` (`reserved_peak_mib + observed_idle_context_mib <= 7,500 MiB` on `8gb-laptop`).
- Precision and placement remain explicit on every `GraphSpec` node — no hidden defaults; `source_weights` stays optional (`None` for scratch graphs).
- Single GPU jobs >6 h and downloads >30 GB require explicit owner confirmation; `Qwen/Qwen2.5-0.5B-Instruct` is already cached in `~/.cache/huggingface/hub/` (zero download needed).
- Leave `src/farabi/eval/sandbox/tools.py` and `tests/eval/sandbox/test_tools.py` strictly untouched.
- Never stage or commit untracked legacy files (`experiments/baseline-*`, `experiments/measure-*`, `reports/`, `scripts/*`, `data/`).
- No bare `bf16` AdamW updates in distillation (`fp32` parameters/master weights required until AMP is added).
- Pre-registered experiment cards before any GPU measurement run; PR + Greptile review convention before merging to `main`.

## Review Focus

1. **Donor numerical fidelity (`RMSNorm` `fp32` variance, `rotate_half` RoPE, `qkv_bias` vs `o_bias`, `intermediate_size`, `tie_word_embeddings`):** `Qwen2ForCausalLM` has `qkv_bias=True`, `o_bias=False`, `rope_theta=1e6`, `hidden_size=896`, `intermediate_size=4864`, and `tie_word_embeddings=True`; `LlamaForCausalLM` has `qkv_bias=False`. Tests in Tasks 2–3 pin exact parity on both configs.
2. **Missing/extra/tied `safetensors` keys on load:** Tied checkpoints omit `lm_head.weight` while untied checkpoints include it; loader must fail loudly on any missing non-tied key, unexpected key, or shape/dtype mismatch (pinned in Task 3).
3. **RoPE position offset drift during chunked/incremental decode:** With `state=(past_k, past_v)`, `RoPEAttention` must apply RoPE at positions `[past_len, past_len + q_len)` — never `[0, q_len)` — verified against full-sequence forward across chunk splits (pinned in Task 2).
4. **Activation cache VRAM/disk blow-up & train/val leakage:** Capture streams one batch at a time with `torch.no_grad()` onto CPU/disk with strictly disjoint `train`/`val` sample indices (`overlap == 0`), and `distill_node_local` never loads the HF donor (pinned in Task 5).
5. **Multi-GPU bare-`cuda` preflight regression (PR #3 P2 carryover) & silent non-finite distillation loss:** Revert `src/farabi/train/scratch.py:161,178` back to `torch.device(cfg.device)` / `cfg.device` (Task 1), and fail loudly on non-finite loss or `max_abs_diff`/`kl` threshold violations (Tasks 4–5).

---

## File Map

| Path | Responsibility |
|---|---|
| `src/farabi/core/graph.py` | Add optional `source_weights: dict[str, Any] | None = None` field to `GraphSpec` (`load`/`save`/`to_dict`). |
| `src/farabi/train/scratch.py` | PR #3 P2 carryover: lines 161 & 178 use `torch.device(cfg.device)` / `cfg.device`. |
| `tests/core/test_isolation.py` | Extend `ISOLATED_SUBDIRS` to `("core", "plugins", "profiles", "train", "bench")`. |
| `src/farabi/plugins/norms.py` | Pure-PyTorch `RMSNorm(d_model, eps=1e-6)` computing variance in `fp32` (matching HF). |
| `src/farabi/plugins/encoders/token_embed.py` | `TokenEmbedEncoder`: plain `nn.Embedding(vocab_size, d_model)` with zero positional addition. |
| `src/farabi/plugins/mixers/rope_attn.py` | `RoPEAttention`: `RMSNorm`, GQA, explicit `head_dim`, `qkv_bias`/`o_bias`, `rope_theta`, dual-mode KV cache with exact `past_len` RoPE offset. |
| `src/farabi/plugins/channels/rms_swiglu.py` | `RMSSwiGLUMLP`: `RMSNorm` + `gate_proj`/`up_proj`/`down_proj` with exact `intermediate_size` (no bias). |
| `src/farabi/plugins/readouts/rms_lm_head.py` | `RMSLMHead`: `RMSNorm` + linear projection (`tied_weight` optional) with `logits_to_keep`. |
| `src/farabi/plugins/__init__.py` | Register the 4 donor-compatible plugins with exact `NodeMemoryHint` estimators. |
| `src/farabi/adapters/__init__.py` | Package exports for donor transplant and parity verification. |
| `src/farabi/adapters/llama_like.py` | Config/weight mapper for `LlamaForCausalLM` and `Qwen2ForCausalLM` -> `GraphSpec` + `model.safetensors` + `provenance.json`. |
| `src/farabi/adapters/package.py` | HF-free loader `load_graph_package(package_dir, *, profile=None, mode="eval")` reading `graph.yaml` + `model.safetensors`. |
| `src/farabi/adapters/parity.py` | `verify_logit_parity(...)` for full-sequence eval and incremental decode (`max_abs_diff`, `mean_abs_diff`, `max_kl`, `top1_agreement`). |
| `src/farabi/train/distill.py` | Offline disk-cached activation capture (`cache_node_activations`) + block-local distillation (`distill_node_local`) + `fp32` AdamW + JSONL events. |
| `src/farabi/cli.py` | Add `farabi transplant` and `farabi distill node` subcommands. |
| `experiments/phase3-*/card.yaml` | Pre-registered cards for Qwen2.5-0.5B parity gate and 1-block DeltaNet/looped distillation. |
| `docs/experiments/2026-12-22-phase3-transplant-and-distill.md` | Measured parity + distillation proof report (scopes, hardware, VRAM, wall/monotonic seconds, kernel provenance). |

---

### Task 1: `GraphSpec.source_weights`, Isolation Extension & PR #3 P2 Carryover

**Files:**
- Modify: `src/farabi/core/graph.py` (`GraphSpec`, `to_dict`, `load_graph_spec`)
- Modify: `src/farabi/train/scratch.py:161,178`
- Modify: `tests/core/test_isolation.py`
- Modify: `src/farabi/bench/scratch_compare.py:42-60` (preserve `source_weights` in `_clone_spec_with_override`)
- Test: `tests/core/test_graph_and_parity.py`, `tests/train/test_smoke_and_scratch.py`

**Interfaces:**
- Produces: `GraphSpec.source_weights: dict[str, Any] | None = None` (validated as `Mapping` or `None`, deep-copied on load and `to_dict()`, omitted from serialized dict only when `None` or written as `None` — choose write when not `None` so existing Phase 1–2 YAML outputs stay clean).

- [ ] **Step 1: Write failing tests**
  - `test_graph_spec_roundtrips_source_weights`: saves/reloads a `GraphSpec` with `source_weights={"format": "safetensors", "path": "model.safetensors", "adapter": "llama_like", "donor_id": "Qwen/Qwen2.5-0.5B-Instruct"}` and rejects non-mapping `source_weights` (e.g., list/string) with `ValueError`.
  - `test_train_inner_preserves_bare_cuda_device_for_preflight`: monkeypatches `run_preflight_smoke`, `build_model`, `gpu_slot`, `_val_loss`, `_load_bytes` to verify `_train_inner` passes `device="cuda"` (not `"cuda:0"`) when `cfg.device == "cuda"`.
- [ ] **Step 2: Run tests to verify failure**
  - Run: `uv run pytest tests/core/test_graph_and_parity.py -k source_weights tests/train/test_smoke_and_scratch.py -k bare_cuda -v`
  - Expected: FAIL (`unexpected keyword argument 'source_weights'`, `device == 'cuda:0'`).
- [ ] **Step 3: Implement minimal changes**
  - Add `source_weights: dict[str, Any] | None = None` to `GraphSpec`, parse/validate in `load_graph_spec`, emit in `to_dict()` when not `None`, and preserve in `scratch_compare._clone_spec_with_override`.
  - Revert `src/farabi/train/scratch.py:161` to `device = torch.device(cfg.device)` and line 178 to `device=cfg.device`.
  - Extend `ISOLATED_SUBDIRS` in `tests/core/test_isolation.py` to `("core", "plugins", "profiles", "train", "bench")`.
- [ ] **Step 4: Run targeted tests**
  - Run: `uv run pytest tests/core/test_isolation.py tests/core/test_graph_and_parity.py tests/train/test_smoke_and_scratch.py tests/bench/test_scratch_compare.py -q`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git commit -m "feat(core): add optional source_weights to GraphSpec, widen isolation check, fix bare cuda preflight"`

---

### Task 2: Pure-PyTorch Donor-Compatible Plugins (`RMSNorm`, `token_embed`, `rope_attn`, `rms_swiglu`, `rms_lm_head`)

**Files:**
- Create: `src/farabi/plugins/norms.py`
- Create: `src/farabi/plugins/encoders/token_embed.py`
- Create: `src/farabi/plugins/mixers/rope_attn.py`
- Create: `src/farabi/plugins/channels/rms_swiglu.py`
- Create: `src/farabi/plugins/readouts/rms_lm_head.py`
- Modify: `src/farabi/plugins/__init__.py`
- Test: `tests/plugins/test_donor_plugins.py`

**Interfaces:**
- Produces:
  - `RMSNorm(d_model: int, eps: float = 1e-6)` (`self.weight: nn.Parameter`, variance computed in `fp32`, output cast back to `x.dtype`).
  - `TokenEmbedEncoder(vocab_size: int, d_model: int)` (`self.embed: nn.Embedding`, registered as `("encoder", "token_embed")`, `state_scaling="none"`, no positional addition).
  - `RoPEAttention(d_model: int, n_heads: int, n_kv_heads: int | None = None, head_dim: int | None = None, qkv_bias: bool = False, o_bias: bool = False, rope_theta: float = 10000.0, rms_norm_eps: float = 1e-6)` (`self.norm`, `q_proj`, `k_proj`, `v_proj`, `o_proj`; registered as `("mixer", "rope_attn")`, `state_scaling="O(T)"`). Applies standard HF `rotate_half` RoPE (`cos`/`sin` computed in `fp32`, cast to `q.dtype`) at positions `[past_len, past_len + q_len)`.
  - `RMSSwiGLUMLP(d_model: int, intermediate_size: int, rms_norm_eps: float = 1e-6)` (`self.norm`, `gate_proj`, `up_proj`, `down_proj`, `bias=False`; registered as `("channel", "rms_swiglu")`, `state_scaling="none"`).
  - `RMSLMHead(d_model: int, vocab_size: int, rms_norm_eps: float = 1e-6, tied_weight: nn.Parameter | None = None)` (`self.norm`, `self.weight`; registered as `("readout", "rms_lm_head")`, `state_scaling="none"`, supports `ctx.logits_to_keep`).
  - All 4 plugins registered in `register_builtin_plugins()` with exact `NodeMemoryHint` estimators (validate positive ints, finite `eps > 0`, finite `rope_theta > 0`, `n_heads % n_kv_heads == 0`).

- [ ] **Step 1: Write failing tests in `tests/plugins/test_donor_plugins.py`**
  - `test_rmsnorm_matches_fp32_reference_under_bf16`: verifies `RMSNorm` matches manual `fp32` variance formula on `fp32` and `bf16` inputs.
  - `test_rope_attn_full_vs_chunked_and_token_by_token_parity`: verifies `state=None` eval matches `[0:3] + [3:7]` chunked decode AND token-by-token decode (`atol=1e-5`) for both `qkv_bias=True, o_bias=False` (Qwen2-style) and `qkv_bias=False` (Llama-style) with GQA (`n_heads=4, n_kv_heads=2`) and non-default `head_dim`.
  - `test_rope_attn_handles_seq_len_zero_and_bad_config`: checks `seq_len=0` decode/eval and rejects invalid `rope_theta`/`eps`/`head_dim`.
  - `test_rms_swiglu_non_integer_intermediate_size`: verifies `d_model=64, intermediate_size=172` forward/backward and exact estimator param count.
  - `test_rms_lm_head_tied_and_untied_logits_to_keep`: verifies `logits_to_keep=2`, tied weight identity, and estimator param counts (tied vs untied).
  - `test_donor_plugin_estimators_match_actual_param_counts`: instantiates all 4 plugins and checks `estimator(cfg, "bf16").param_count == sum(p.numel() for p in mod.parameters())` and `rope_attn` `state_bytes_per_token == 2 * n_kv_heads * head_dim * 2`.
- [ ] **Step 2: Run tests to verify failure**
  - Run: `uv run pytest tests/plugins/test_donor_plugins.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `norms.py`, the 4 plugin modules, and register them in `src/farabi/plugins/__init__.py`**
  - Note: reuse existing `_is_positive_int` and `_is_finite_number` helpers in `plugins/__init__.py`. Compute `inv_freq` on demand (no persistent buffer) so `state_dict` keys match exact parameter names with zero unexpected buffer keys when loading safetensors.
  - Update `validate_graph_with_estimate` in `src/farabi/core/graph.py`: only enforce `encoder max_seq_len < target_context` when `max_seq_len` is declared (plain `token_embed` has no hard position buffer; RoPE computes positions dynamically).
- [ ] **Step 4: Run tests to verify pass**
  - Run: `uv run pytest tests/plugins/test_donor_plugins.py tests/core/test_isolation.py tests/core/test_graph_and_parity.py -q`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git commit -m "feat(plugins): add RMSNorm, token_embed, rope_attn, rms_swiglu, and rms_lm_head for donor parity"`

---

### Task 3: `LlamaForCausalLM` / `Qwen2ForCausalLM` Adapter & HF-Free Package Loader

**Files:**
- Create: `src/farabi/adapters/__init__.py`
- Create: `src/farabi/adapters/llama_like.py`
- Create: `src/farabi/adapters/package.py`
- Test: `tests/adapters/test_llama_like_adapter.py`

**Interfaces:**
- Produces:
  - `build_llama_like_spec(hf_config: Mapping[str, Any], *, graph_id: str, target_profile: str, precision: str, placement: str, license: str = "unknown", source_weights: dict[str, Any] | None = None) -> GraphSpec` (supports `model_type in {"llama", "qwen2"}`; maps `hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, optional `head_dim`, `intermediate_size`, `vocab_size`, `rms_norm_eps`, `rope_theta` including HF v5 `rope_parameters["rope_theta"]`, `tie_word_embeddings`, and `qkv_bias=(model_type == "qwen2")` / `o_bias=False`).
  - `map_llama_like_state_dict(hf_state_dict: Mapping[str, Tensor], spec: GraphSpec) -> dict[str, Tensor]` (maps `model.embed_tokens.weight` -> `encoder.embed.weight`, `model.layers.{i}.input_layernorm.weight` -> `nodes.attn_{i}.norm.weight`, `model.layers.{i}.self_attn.{q,k,v,o}_proj.{weight,bias}` -> `nodes.attn_{i}.{q,k,v,o}_proj.{weight,bias}`, `model.layers.{i}.post_attention_layernorm.weight` -> `nodes.mlp_{i}.norm.weight`, `model.layers.{i}.mlp.{gate,up,down}_proj.weight` -> `nodes.mlp_{i}.{gate,up,down}_proj.weight`, `model.norm.weight` -> `readouts.lm_head.norm.weight`, and `lm_head.weight` -> `readouts.lm_head.weight` when untied). Fails loudly on missing required keys or unexpected tensor shapes.
  - `transplant_hf_model(model_id: str, *, out_dir: Path, profile: HardwareProfile, precision: str = "bf16", placement: str = "cuda:0", license: str | None = None, local_files_only: bool = False) -> Path` (loads HF model on CPU first with `dtype` matching `precision`, maps spec + state dict, writes `graph.yaml`, `model.safetensors`, and `provenance.json` containing `donor_id`, `model_type`, `git_sha`, `git_dirty`, `precision`, `placement`, `tie_word_embeddings`, `param_count`; unloads HF model cleanly).
  - `load_graph_package(package_dir: Path, *, profile: HardwareProfile | None = None, mode: str = "eval", registry: PluginRegistry = REGISTRY) -> ModularModel` in `src/farabi/adapters/package.py` (ZERO `transformers` import! Loads `graph.yaml`, validates against `profile` before allocation, builds `ModularModel`, loads `model.safetensors` via `safetensors.torch.load_file`, enforces exact key/shape match while permitting omitted `readouts.lm_head.weight` iff `tied_from` is set, and rejects extra/missing keys loudly).

- [ ] **Step 1: Write failing tests in `tests/adapters/test_llama_like_adapter.py`**
  - `test_build_and_load_tiny_qwen2_tied_roundtrip`: constructs a tiny in-memory `Qwen2ForCausalLM` (`Qwen2Config`, 2 layers, `hidden_size=64`, `intermediate_size=172`, `num_attention_heads=4`, `num_key_value_heads=2`, `vocab_size=128`, `tie_word_embeddings=True`), maps spec + state dict, saves package (`graph.yaml` + `model.safetensors` + `provenance.json`), reloads via `load_graph_package` (with `transformers` NOT needed by loader), and verifies exact parameter equality and `logits` match (`atol=1e-5`) vs HF `Qwen2ForCausalLM`!
  - `test_build_and_load_tiny_llama_untied_roundtrip`: same for `LlamaForCausalLM` (`LlamaConfig`, `tie_word_embeddings=False`, `qkv_bias=False`), verifying `readouts.lm_head.weight` is distinct from `encoder.embed.weight` and matches HF logits (`atol=1e-5`).
  - `test_map_state_dict_rejects_missing_and_mismatched_keys`: verifies `ValueError` on dropped `nodes.attn_0.q_proj.weight`, wrong shape, and unexpected extra key in `load_graph_package`.
  - `test_build_spec_rejects_unsupported_model_type`: verifies `model_type="gpt2"` raises `ValueError`.
  - `test_package_loader_has_no_transformers_import`: AST check confirming `src/farabi/adapters/package.py` imports neither `transformers` nor `bitsandbytes`.
- [ ] **Step 2: Run tests to verify failure**
  - Run: `uv run pytest tests/adapters/test_llama_like_adapter.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `src/farabi/adapters/{__init__,llama_like,package}.py`**
  - Note: on `transformers 5.23.0`, read `rope_theta` from `hf_config.get("rope_theta")` with fallback to `(hf_config.get("rope_parameters") or {}).get("rope_theta", 10000.0)` and check `config.to_dict()` explicitly on the real `Qwen2Config`/`LlamaConfig`.
- [ ] **Step 4: Run tests to verify pass**
  - Run: `uv run pytest tests/adapters/test_llama_like_adapter.py -q`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git commit -m "feat(adapters): add llama/qwen2 GraphSpec transplant adapter and HF-free safetensors package loader"`

---

### Task 4: Mandatory Logit-Parity Gate (`verify_logit_parity`)

**Files:**
- Create: `src/farabi/adapters/parity.py`
- Modify: `src/farabi/adapters/__init__.py`
- Test: `tests/adapters/test_parity.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class ParityReport`: `passed: bool`, `dtype: str`, `n_prompts: int`, `max_abs_diff: float`, `mean_abs_diff: float`, `max_kl: float`, `top1_agreement: float`, `decode_max_abs_diff: float`, `decode_top1_agreement: float`, `thresholds: dict[str, float]`, `per_prompt: list[dict[str, float]]`.
  - `DEFAULT_PARITY_THRESHOLDS = {"fp32": {"max_abs_diff": 1e-4, "max_kl": 1e-6, "top1_agreement": 1.0}, "bf16": {"max_abs_diff": 0.25, "max_kl": 1e-2, "top1_agreement": 0.99}}` (explicitly parameterized and stamped into every report; `bf16` tolerance covers accumulated matmul rounding over 24+ layers while catching any norm/RoPE/bias bug immediately — calibrate during Task 7's real Qwen2.5-0.5B smoke run!).
  - `verify_logit_parity(hf_model: nn.Module, modular_model: ModularModel, token_batches: Sequence[Tensor], *, dtype: str, thresholds: Mapping[str, float] | None = None, check_decode: bool = True) -> ParityReport` (runs both models in `eval()` under `torch.no_grad()`, checks finite logits and identical shapes, computes `KL(softmax(hf_fp32) || softmax(mod_fp32))` and `top1_agreement`, and when `check_decode=True`, runs prefill (`[:-1]`) + 1-token decode (`[-1:]`) on `modular_model` and compares final-token logits against `hf_model`). Raises `ValueError` on non-finite logits or mismatched shapes/dtypes.

- [ ] **Step 1: Write failing tests in `tests/adapters/test_parity.py`**
  - `test_verify_logit_parity_passes_on_transplanted_tiny_qwen2`: checks `report.passed is True`, `report.top1_agreement == 1.0`, `report.decode_top1_agreement == 1.0`, `report.max_kl < 1e-6` in `fp32`.
  - `test_verify_logit_parity_fails_on_corrupted_weight_or_wrong_rope`: perturbs `nodes.attn_0.o_proj.weight` slightly and verifies `report.passed is False` with raised `max_abs_diff`/`max_kl`.
  - `test_verify_logit_parity_rejects_nan_logits_and_empty_prompts`: checks `ValueError` cleanly.
- [ ] **Step 2: Run tests to verify failure**
  - Run: `uv run pytest tests/adapters/test_parity.py -v`
  - Expected: FAIL.
- [ ] **Step 3: Implement `src/farabi/adapters/parity.py` and export from `src/farabi/adapters/__init__.py`**
- [ ] **Step 4: Run tests to verify pass**
  - Run: `uv run pytest tests/adapters/test_parity.py -q`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git commit -m "feat(adapters): add HF-vs-ModularModel logit and decode parity gate"`

---

### Task 5: Offline Activation-Cached Block-Local Distillation (`src/farabi/train/distill.py`)

**Files:**
- Create: `src/farabi/train/distill.py`
- Modify: `src/farabi/train/__init__.py`
- Test: `tests/train/test_distill.py`

**Interfaces:**
- Produces:
  - `@dataclass class DistillConfig`: `node_id: str`, `replacement_plugin: str`, `replacement_kind: str`, `replacement_config: dict[str, Any]`, `max_steps: int`, `batch_size: int`, `lr: float = 1e-3`, `grad_clip: float = 1.0`, `cosine_weight: float = 0.1`, `seed: int = 0`, `device: str = "cpu"`, `max_minutes: float = 10.0`.
  - `@dataclass class DistillResult`: `node_id: str`, `replacement_plugin: str`, `train_loss: float`, `val_mse: float`, `val_cosine: float`, `steps: int`, `wall_seconds: float`, `monotonic_seconds: float`, `peak_vram_mib: float`, `idle_context_mib: float`, `total_estimated_mib: float`, `kernel_backends: dict[str, str]`, `weights_path: Path`.
  - `cache_node_activations(model: ModularModel, node_id: str, train_batches: Sequence[Tensor], val_batches: Sequence[Tensor], *, out_dir: Path, cache_dtype: str = "bf16") -> Path` (attaches a forward hook on `model.nodes[node_id]` in `eval()`/`torch.no_grad()`, asserts strictly disjoint prompt hashes/tensors between `train_batches` and `val_batches` with `overlap == 0` when non-empty, writes `train.pt`, `val.pt`, and `meta.json` on CPU — never keeping the full activation tensor set on GPU). Note: caller validates `node_id in model.nodes` and checks `train_batches`/`val_batches` non-empty.
  - `distill_node_local(cache_dir: Path, cfg: DistillConfig, *, out_weights_path: Path, profile: HardwareProfile, events_path: Path | None = None) -> DistillResult` (builds ONLY the replacement plugin node in `fp32` on `cfg.device` — donor is NOT loaded — checks `max_minutes <= MAX_GPU_MINUTES` on CUDA, wraps CUDA in `gpu_slot` + `VramMeter`, runs 1-batch shape/finiteness preflight, trains with AdamW on `MSE + cosine_weight * (1 - cosine_similarity)` including any `last_aux_loss` if emitted by the replacement node, evaluates `val_mse` and `val_cosine` on held-out `val.pt`, saves `safetensors` weights to `out_weights_path`, and emits JSONL events).

- [ ] **Step 1: Write failing tests in `tests/train/test_distill.py`**
  - `test_cache_and_distill_rope_attn_to_gated_deltanet_cpu`: captures activations of `attn_1` from a tiny 2-layer `ModularModel` (built from `token_embed` + `rope_attn` + `rms_swiglu` + `rms_lm_head`), writes CPU cache, deletes donor model, runs `distill_node_local` replacing `attn_1` with `gated_deltanet` (`d_model=64, n_heads=4`), asserts `val_mse` strictly decreases vs step-0 init, `val_cosine` is finite, `events.jsonl` has `run_started`/`preflight_result`/`step_metrics`/`run_finished`, and `out_weights_path` loads cleanly via `safetensors.torch.load_file`.
  - `test_cache_node_activations_rejects_overlap_and_unknown_node`: verifies `ValueError` if identical batch appears in both train and val splits or `node_id` is missing.
  - `test_distill_node_local_rejects_nonfinite_loss_and_handles_aux_loss`: verifies `FloatingPointError` on injected NaN and confirms `moe_routed` replacement collects `last_aux_loss`.
  - `test_distill_module_has_no_hf_imports`: covered automatically by `tests/core/test_isolation.py` (which now scans `train/`).
- [ ] **Step 2: Run tests to verify failure**
  - Run: `uv run pytest tests/train/test_distill.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `src/farabi/train/distill.py` and export from `src/farabi/train/__init__.py`**
- [ ] **Step 4: Run tests to verify pass**
  - Run: `uv run pytest tests/train/test_distill.py tests/core/test_isolation.py -q`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git commit -m "feat(train): add offline activation-cached block-local node distillation"`

---

### Task 6: CLI Commands (`farabi transplant` & `farabi distill node`)

**Files:**
- Modify: `src/farabi/cli.py`
- Test: `tests/test_cli_graph.py` (or new `tests/adapters/test_cli_transplant.py`)

**Interfaces:**
- Produces:
  - `farabi transplant --model <hf_id> --profile <yaml> --precision {bf16,fp32} --placement <str> --out <dir> [--verify-parity] [--local-files-only] [--prompt-count 4]` -> writes `graph.yaml`, `model.safetensors`, `provenance.json`, prints JSON summary (including `parity` report when `--verify-parity` is passed; exits non-zero if parity fails).
  - `farabi distill node --package <dir> --profile <yaml> --node <node_id> --plugin <plugin> --kind <kind> --plugin-config <json> --data <txt> --steps <int> --seq-len <int> --batch-size <int> --device <str> --cache-dir <dir> --out <safetensors> [--events <jsonl>]` -> caches disjoint train/val activations from the package on CPU/GPU, unloads donor, runs `distill_node_local`, prints JSON result (with `kernel_backends`, `val_mse`, `val_cosine`, `peak_vram_mib`).

- [ ] **Step 1: Write failing CLI tests**
  - `test_cli_transplant_help_and_distill_node_cpu_end_to_end`: verifies `farabi transplant --help`, `farabi distill node --help`, and runs `farabi distill node` end-to-end on CPU against a tiny saved package (from `tests/adapters/test_llama_like_adapter.py` helper) replacing `attn_1` with `causal_conv` for 3 steps, checking JSON output keys and saved `.safetensors`.
- [ ] **Step 2: Run test to verify failure**
  - Run: `uv run pytest tests/adapters/test_cli_transplant.py -v`
  - Expected: FAIL (`invalid choice: 'transplant'`).
- [ ] **Step 3: Wire `transplant` and `distill node` in `src/farabi/cli.py`**
  - Keep lazy imports inside handlers matching existing `_graph_validate`/`_eval`/`_bench_scratch` pattern so `farabi graph validate` and `farabi plugins list` never import `transformers`.
- [ ] **Step 4: Run test to verify pass**
  - Run: `uv run pytest tests/adapters/test_cli_transplant.py tests/test_cli_graph.py -q`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git commit -m "feat(cli): add farabi transplant and farabi distill node commands"`

---

### Task 7: Real Donor Proof Run (`Qwen/Qwen2.5-0.5B-Instruct` Parity Gate + 1-Block `gated_deltanet` Distillation on RTX 5070)

**Files:**
- Create: `experiments/phase3-transplant-qwen25-05b-parity/card.yaml`
- Create: `experiments/phase3-distill-qwen25-05b-deltanet/card.yaml`
- Create: `docs/experiments/2026-12-22-phase3-transplant-and-distill.md`

**Interfaces:**
- Uses the locally cached `Qwen/Qwen2.5-0.5B-Instruct` snapshot (`--local-files-only`, zero downloads), `profiles/8gb-laptop.yaml`, and `data/scratch_corpus.txt` (existing gitignored code corpus — tokenized with Qwen2.5's own tokenizer, disjoint train/val slices).

- [ ] **Step 1: Pre-register both experiment cards before spending GPU time**
  - `phase3-transplant-qwen25-05b-parity`: hypothesis (`ModularModel` matches HF `Qwen/Qwen2.5-0.5B-Instruct` in `bf16` and `fp32` within parity thresholds on 8 fixed prompts, full + decode), metric (`top1_agreement`, `max_kl`, `max_abs_diff`), win_margin (`top1_agreement >= 0.99` in `bf16` / `1.0` in `fp32`).
  - `phase3-distill-qwen25-05b-deltanet`: hypothesis (replacing 1 mid-depth `rope_attn` node, e.g. `attn_12`, with `gated_deltanet` via offline activation caching reduces held-out `val_mse` and improves `val_cosine` within `8gb-laptop` VRAM budget), metric (`val_mse`, `val_cosine`), win_margin (`val_mse` lower than step-0 init, `peak_vram_mib + idle_context_mib <= 7500`).
- [ ] **Step 2: Run `farabi transplant --verify-parity` on RTX 5070 (`--local-files-only`)**
  - Record exact `max_abs_diff`, `mean_abs_diff`, `max_kl`, `top1_agreement`, `decode_max_abs_diff`, `decode_top1_agreement`, `weights_mib`, `state_mib`, `total_estimated_mib`, measured `peak_vram_mib`, and `hardware_profile()` (keep exported package & caches in gitignored `reports/` / `data/` — never commit model weights!).
  - Calibrate and verify `bf16` `DEFAULT_PARITY_THRESHOLDS` only if measured `bf16` noise genuinely differs across 24 layers (document exact numbers if updated; never loosen thresholds silently).
- [ ] **Step 3: Run bounded 100-step block-local distillation on RTX 5070 replacing `attn_12` with `gated_deltanet` (`torch-fallback`)**
  - Record step-0 vs step-100 `val_mse`, `val_cosine`, `peak_vram_mib`, `idle_context_mib`, `monotonic_seconds`, `wall_seconds`, `kernel_backends`.
- [ ] **Step 4: Write `docs/experiments/2026-12-22-phase3-transplant-and-distill.md` and record results on both cards**
  - Clearly disclose scope: 1-block 100-step offline distillation proof (not full end-to-end model healing — that lives in Plan 4 / Rung 3 LoRA).
- [ ] **Step 5: Run full non-GPU suite + targeted GPU suite**
  - `uv run pytest -m "not gpu" -q` and `uv run pytest -m gpu -q` (if fast) or targeted GPU files.
- [ ] **Step 6: Commit cards + doc**
  - `git commit -m "exp(phase3): record Qwen2.5-0.5B parity gate and 1-block gated_deltanet distillation proof"`

---

## Self-Review Check

- **Spec coverage:** Covers Phase 3 of Spec §6 (`LlamaForCausalLM` + `Qwen2ForCausalLM` adapter, `GraphSpec.source_weights` from §5.3, mandatory logit-parity gate from §5.5, offline activation-cached block-local distillation from §5.5 Rung 2), plus PR #3 P2 carryover (`scratch.py:161,178`) and `tests/core/test_isolation.py` expansion to `profiles/` and `train/`. Defers full `farabi export` hardware re-targeting, `ml_workflow` / `ml_bwrap`, and minimal local agent loop to Plan 4 (matching Spec §6 Phase 4).
- **Type consistency:** `GraphSpec.source_weights`, `build_llama_like_spec`, `map_llama_like_state_dict`, `transplant_hf_model`, `load_graph_package`, `ParityReport`, `verify_logit_parity`, `DistillConfig`, `DistillResult`, `cache_node_activations`, `distill_node_local` match verbatim across tasks.
- **Scope & safety:** Reuses locally cached `Qwen/Qwen2.5-0.5B-Instruct` (zero downloads, Apache-2.0, ~1 GB `bf16`); no weights committed to git; pure-PyTorch plugins keep `core`/`plugins`/`profiles`/`train`/`bench` completely free of HF imports.
