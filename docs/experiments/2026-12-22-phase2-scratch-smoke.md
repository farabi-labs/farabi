# Phase 2 Scratch Smoke Proof (100 Steps, `8gb-laptop`)

> **Scope notice:** This is a **100-step architectural smoke comparison, not a converged scaling law.** All 5 runs are recorded with `status: measured` to verify end-to-end CUDA training stability, VRAM headroom, finite validation loss, kernel backend provenance, and equal-budget runner plumbing. Do not treat 100-step deltas as final architectural rankings.

## Setup

- **Hardware profile:** `profiles/8gb-laptop.yaml` (`vram_budget_mib: 7500`, `idle_context_mib: 550`, `target_context: 8192`)
- **Measured hardware:** `NVIDIA GeForce RTX 5070 Laptop GPU` (`vram_mib: 8123`, `ram_gb: 15.3`, `torch: 2.15.0+cu134`)
- **Corpus:** `data/scratch_corpus.txt` (gitignored; concatenation of all 62 sorted `*.py` files under `src/farabi/`, 272,426 bytes; disjoint 90/10 train/val split, zero downloads)
- **Budget & hyperparameters:** `--steps 100 --minutes 3 --seq-len 128 --batch-size 16 --seed 0 --device cuda --precision fp32` (`204,800` training tokens per graph; `lr=1e-3`, `grad_clip=1.0`, `val_windows=64`, `aux_loss_weight=0.01` when applicable)
- **Raw report:** `reports/phase2-scratch-smoke.json` (gitignored)
- **Base commit:** `8f1eaa5` (`feat/phase2-post-transformer-plugins`)
- **Command:**
  ```bash
  uv run farabi bench scratch \
    --graphs configs/graphs/micro-transformer-baseline.yaml,configs/graphs/micro-hybrid-deltanet.yaml,configs/graphs/micro-looped-transformer.yaml,configs/graphs/micro-moe-sparse.yaml,configs/graphs/micro-memory-augmented.yaml \
    --profile profiles/8gb-laptop.yaml \
    --data data/scratch_corpus.txt \
    --steps 100 --minutes 3 --seq-len 128 --batch-size 16 --seed 0 \
    --device cuda --precision fp32 \
    --out reports/phase2-scratch-smoke.json
  ```

## Measured Results

| Card ID | Graph ID | Axis | `distinct_params` | `active_per_token` | `val_loss` | `steps` | `peak_vram_mib` | `tokens_per_s` | `monotonic_seconds` | `wall_seconds` | `kernel_backends` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `phase2-scratch-baseline` | `micro-transformer-baseline` | `baseline` | 758,528 | 791,296 | 2.633883 | 100 | 134.0 | 295,762.5 | 0.692448 | 0.692449 | `causal_conv1d=torch-fallback`, `flash_linear_attention=torch-fallback` |
| `phase2-scratch-hybrid-deltanet` | `micro-hybrid-deltanet` | `A` | 1,070,336 | 1,103,104 | 2.311700 | 100 | 470.0 | 7,984.8 | 25.648681 | 25.648683 | `causal_conv1d=torch-fallback`, `flash_linear_attention=torch-fallback` |
| `phase2-scratch-looped` | `micro-looped-transformer` | `B` | 395,776 | 791,296 | 2.687404 | 100 | 130.0 | 424,380.6 | 0.482586 | 0.482587 | `causal_conv1d=torch-fallback`, `flash_linear_attention=torch-fallback` |
| `phase2-scratch-moe` | `micro-moe-sparse` | `D` | 1,020,160 | 1,052,928 | 2.650272 | 100 | 174.0 | 118,289.3 | 1.731348 | 1.731349 | `causal_conv1d=torch-fallback`, `flash_linear_attention=torch-fallback` |
| `phase2-scratch-memory` | `micro-memory-augmented` | `A` | 908,544 | 941,312 | 2.508440 | 100 | 276.0 | 18,318.1 | 11.180204 | 11.180206 | `causal_conv1d=torch-fallback`, `flash_linear_attention=torch-fallback` |

Total measured `monotonic_seconds` across all 5 graphs: `39.735267` s (`0.01104` GPU-hours).

## Acceptance Checks

- **Zero OOM:** Pass — all 5 graphs completed all 100 steps cleanly.
- **Finite `val_loss`:** Pass — range `2.311700` to `2.687404`.
- **VRAM budget (`< 7,500 MiB`):** Pass — measured `peak_vram_mib` ranged from `130.0` to `470.0` MiB (even adding the profile's `idle_context_mib: 550`, peak estimated total is ~`1,020` MiB).
- **Kernel provenance:** Pass — `detect_kernel_backends()` reported `"torch-fallback"` for both `causal_conv1d` and `flash_linear_attention`.
- **Pre-registration:** Pass — all 5 `experiments/phase2-scratch-*/card.yaml` files were created and validated before running GPU, then updated with `status: measured`.

## Methodological Caveats & Known Conventions

1. **100-step smoke comparison, not converged:** `micro-hybrid-deltanet` and `micro-memory-augmented` achieved lower `val_loss` at step 100 (`-0.3222` and `-0.1254` vs baseline), while `micro-moe-sparse` (`+0.0164`) and `micro-looped-transformer` (`+0.0535`) were slightly higher. These architectures are **not** strictly iso-parameter (for example, `micro-hybrid-deltanet` has 1,070,336 distinct params with SwiGLU MLPs vs 758,528 with GELU MLPs on the baseline; `micro-looped-transformer` has 395,776 distinct params, 47.8% fewer than baseline, while matching `active_per_token` at 791,296).
2. **`active_per_token` accounting convention:** `count_params()` counts the tied `lm_head` twice (`+32,768` = `128 * 256` on sequential graphs, hence `active_per_token - distinct_params = 32,768` for baseline, hybrid-deltanet, moe, and memory) and counts all `n_experts` inside `moe_routed` rather than only `top_k` active experts.
3. **Pure-PyTorch fallback kernels:** `gated_deltanet` and `causal_conv` execute on pure-PyTorch `"torch-fallback"` paths because optional compiled `fla` / `causal_conv1d` packages are not installed. This accounts for the large throughput gap (`micro-hybrid-deltanet` at `7,984.8` tok/s vs baseline at `295,762.5` tok/s) and the sequential recurrence overhead in `slot_working_memory` (`18,318.1` tok/s).
4. **`fp32` AdamW precision:** Runs explicitly used `--device cuda --precision fp32` to avoid pure-`bf16` AdamW weight-update stalls until mixed-precision master weights/AMP are added.
