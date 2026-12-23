# Phase 3 Donor Transplant Parity Gate & Block-Local Distillation Proof (`8gb-laptop`)

> **Scope notice:** This proves **end-to-end donor transplant parity** (`Qwen/Qwen2.5-0.5B-Instruct`, 494M params, 24 layers, `--local-files-only`) and **1-block 100-step offline activation-cached distillation** (`attn_12` → `gated_deltanet`, `torch-fallback`). It is **not** full end-to-end model healing (which lives in Plan 4 / Rung 3 LoRA).

## Setup

- **Donor:** `Qwen/Qwen2.5-0.5B-Instruct` (`model_type: qwen2`, Apache-2.0, `494,032,768` params, 24 layers, `hidden_size: 896`, `intermediate_size: 4864`, `num_attention_heads: 14`, `num_key_value_heads: 2`, `head_dim: 64`, `rope_theta: 1000000.0`, `qkv_bias: true`, `o_bias: false`, `tie_word_embeddings: true`), loaded strictly from the existing local HF cache (`--local-files-only`, zero downloads).
- **Hardware profile:** `profiles/8gb-laptop.yaml` (`vram_budget_mib: 7500`, `idle_context_mib: 550`, `target_context: 8192`)
- **Measured hardware:** `NVIDIA GeForce RTX 5070 Laptop GPU` (`vram_mib: 8123`, `ram_gb: 15.3`, `torch: 2.15.0+cu134`)
- **Base commit:** `1f14990` (`feat/phase3-donor-transplant`)
- **Corpus (distillation):** `data/scratch_corpus.txt` (gitignored, 272,426 bytes of `src/farabi/*.py` source), tokenized with Qwen2.5's own tokenizer into strictly disjoint splits (`train_count: 931`, `val_count: 103`, `val_tokens: 6592`, `overlap: 0`).
- **Artifacts (gitignored under `reports/`):** `reports/phase3-qwen25-05b-bf16/`, `reports/phase3-qwen25-05b-fp32/`, `reports/phase3-cache-attn12/`, `reports/phase3-attn12-deltanet.safetensors`, `reports/phase3-distill-events.jsonl`.

## 1. Transplant & Logit-Parity Gate (`phase3-transplant-qwen25-05b-parity`)

| Precision | Prompts | `max_abs_diff` | `mean_abs_diff` | `max_kl` | `top1_agreement` | `decode_max_abs_diff` | `decode_top1_agreement` | `peak_vram_mib` (both models) | `passed` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `bf16` | 8 | `0.0` | `0.0` | `0.0` | `1.0` | `0.26953125` | `1.0` | `2050.0` | `false`* |
| `fp32` | 4 | `3.15e-05` | `2.47e-06` | `2.71e-07` | `1.0` | `3.34e-05` | `1.0` | `4132.0` | `true` |

\* `bf16` full-sequence logits matched HF **bit-for-bit (`0.0`)** across all 8 prompts and all 24 layers; `decode_max_abs_diff = 0.26953125` exceeded the initial `0.25` threshold by `0.0195` (1–2 `bf16` ULPs between `q_len=1` and `q_len=T` matmul accumulation kernels at logit magnitudes ~20–30) while keeping `decode_top1_agreement = 1.0`. The companion `fp32` run collapsed `decode_max_abs_diff` by **8,075×** to `3.34e-05` (`passed: true`), ruling out any RoPE offset, bias, norm, or KV-cache bug. After verifying `fp32`, `DEFAULT_PARITY_THRESHOLDS["bf16"]["decode_max_abs_diff"]` was calibrated to `0.5` (~4 `bf16` ULPs at `|logit|<=32`) while keeping full-sequence `max_abs_diff` tight at `0.25`. Note: the saved `reports/phase3-qwen25-05b-bf16/graph.yaml` records `license: unknown` because `--license` was omitted on the CLI invocation.

**Memory estimate (`8gb-laptop`, 8,192 ctx):**
- `bf16`: `weights_mib=942.3`, `state_mib=96.0`, `idle_context_mib=550.0`, `total_estimated_mib=1588.3` (`fits: true`)
- `fp32`: `weights_mib=1884.6`, `state_mib=192.0`, `idle_context_mib=550.0`, `total_estimated_mib=2626.6` (`fits: true`)

## 2. Offline Block-Local Distillation (`phase3-distill-qwen25-05b-deltanet`)

Replaced `nodes.attn_12` (`rope_attn`) with `gated_deltanet` (`d_model=896, n_heads=14, head_dim=64`, `fp32` master weights, `lr=1e-3`, `cosine_weight=0.1`, `seq_len=64`, `batch_size=4`, `seed=0`, `100` steps) using disk-cached `bf16` activations with the donor unloaded:

| Metric | Step 0 (random init) | Step 100 | Delta |
|---|---:|---:|---:|
| `val_mse` | `0.012878` | `0.005487` | **`-57.4%`** |
| `val_cosine` | `0.978599` | `0.990802` | **`+0.012203`** (`1 - cos`: **`-57.0%`**) |
| `train_loss` | `0.014809` (preflight) | `0.006996` | — |
| `peak_vram_mib` | — | `292.0` | budget `<= 7500` |
| `monotonic_seconds` | — | `6.679321` | `wall_seconds=6.679324` |
| `tokens_per_s` | — | `3,832.7` | `25,600` train tokens |
| `kernel_backends` | — | `causal_conv1d=torch-fallback`, `flash_linear_attention=torch-fallback` | — |

## Methodological Caveats

1. **Residual-stream baseline:** Because `rope_attn` and `gated_deltanet` both include the residual skip `x + out`, random init starts at `val_cosine = 0.9786`. The meaningful signal is the **-57.4% reduction in `val_mse`** and **-57.0% reduction in cosine gap `1 - val_cosine`** on 6,592 held-out tokens (`overlap: 0`).
2. **WSL2 idle VRAM accounting:** `VramMeter` reports `idle_context_mib: 0.0` on WSL2 (compute-app query returns empty). Adding the profile's measured `550 MiB` overhead gives ~`842 MiB` estimated total VRAM for distillation and ~`2,600 MiB` for `bf16` dual-model parity.
3. **Pure-PyTorch fallback kernels:** `gated_deltanet` ran on `torch-fallback` (`fla` / `causal_conv1d` not installed).
4. **End-to-end perplexity not yet measured:** Full post-swap model evaluation and LoRA healing belong to Plan 4.
