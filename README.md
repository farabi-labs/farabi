# Farabi

**Sovereign local agentic intelligence.** Farabi is open-source, Apache-2.0 software for building, modifying, benchmarking, transplanting, and running **non-Transformer-first modular LLMs** on consumer hardware — using an 8 GB laptop GPU as the universal baseline floor and scaling up cleanly through declarative hardware profiles.

Instead of treating the Transformer (`SoftmaxAttention` + dense MLP + sequential stack + static LM head) as an immovable monolith, every core component in `farabi.core` is a typed, swappable dual-mode plugin (`state=None` parallel training + `CoreState` cached incremental decode).

- **Design Spec:** [docs/superpowers/specs/2026-12-21-farabi-modular-core-design.md](docs/superpowers/specs/2026-12-21-farabi-modular-core-design.md)
- **License:** [Apache-2.0](LICENSE) (`Copyright 2026 ray-aqno`)

---

## What Works Today (Phases 0–3 on `main`)

- **Dual-mode modular core (`farabi.core`):** `CoreState`, plugin contracts, registry with `.describe()` JSON metadata, declarative `GraphSpec` YAML schema (`source_weights` optional), explicit `(precision, placement, mode)` fail-loud validator, hardware-profile VRAM budgeting (`8gb-laptop` floor + `16gb` / `24gb` / `48gb` / `80gb` / multi-GPU templates), and schema-v1 JSONL events. Zero `transformers` or `bitsandbytes` imports in `core/`, `plugins/`, `profiles/`, `train/`, and `bench/`.
- **Post-Transformer & baseline plugins (`farabi.plugins`):**
  - Encoders: `byte`, `token_embed`
  - Sequence mixers: `softmax_attn`, `sliding_attn` (`O(W)`), `causal_conv` (`O(W)`, `torch-fallback`), `gated_deltanet` (`O(1)` `fp32` state, `torch-fallback`), `rope_attn` (dynamic `inv_freq`, GQA, `qkv_bias`/`o_bias`)
  - Channel mixers: `mlp` (GELU/SwiGLU), `sparse_topk`, `moe_routed` (Switch load-balance `aux_loss`), `rms_swiglu`
  - Depth schedules: `sequential`, `damped_loop` (`first`/`last`/`per_loop` cache policies), `adaptive_halt` (ACT ponder loss + chunk-invariant decode)
  - Memory & readouts: `slot_working_memory` (`O(1)`), `lm_head`, `halt_head`, `rms_lm_head`
- **Donor transplant & block-local distillation (`farabi.adapters`, `farabi.train.distill`):**
  - Transplant `LlamaForCausalLM` / `Qwen2ForCausalLM` checkpoints into standalone `graph.yaml` + `model.safetensors` + `provenance.json` packages (HF-free loading via `load_graph_package`).
  - Mandatory full-sequence + incremental-decode parity gate (`verify_logit_parity`), gating `farabi distill node` on `parity_passed: true` unless `--allow-unverified` is passed.
  - Offline activation-cached block-local distillation (`cache_node_activations` + `distill_node_local`, `fp32` master weights, disjoint SHA-256-verified splits).
- **Hardened evaluation & cards (`farabi.eval`, `farabi.cards`):** Provenance + full JSONL transcripts, `strict-v1` JSON-only XML tool parser (`xml-pylit-v1` opt-in), leak-free `toolcall` split, pre-registered experiment cards, `gpu_slot` serialization, and `VramMeter`.

### Verified Proof Runs (RTX 5070 Laptop GPU, 8,151 MiB VRAM)

- **Phase 2 scratch proof (100 steps, `fp32`, `torch-fallback`):** All 5 shipped `configs/graphs/micro-*.yaml` configs trained with zero OOM, finite `val_loss`, and `130–470 MiB` peak VRAM — [docs/experiments/2026-12-22-phase2-scratch-smoke.md](docs/experiments/2026-12-22-phase2-scratch-smoke.md).
- **Phase 3 donor parity (`Qwen/Qwen2.5-0.5B-Instruct`, 494M params, 24 layers):**
  - `bf16`: full-seq **`max_abs_diff = 0.0`**, `max_kl = 0.0`, `top1_agreement = 1.0`, `decode_max_abs_diff = 0.2695 <= 0.5`, `decode_top1_agreement = 1.0`, `2,050 MiB` peak VRAM (both models loaded).
  - `fp32`: `max_abs_diff = 3.15e-5`, `decode_max_abs_diff = 3.34e-5`, `max_kl = 2.71e-7`, `top1_agreement = 1.0`, `4,132 MiB` peak VRAM.
- **Phase 3 block-local distillation (`attn_12` → `gated_deltanet`, 100 steps, `torch-fallback`, `overlap: 0`):** `val_mse` `0.012878 → 0.005487` (**−57.4%**), `val_cosine` `0.978599 → 0.990802` (**−57.0%** gap), **`292.0 MiB`** peak VRAM, `6.68 s` — [docs/experiments/2026-12-22-phase3-transplant-and-distill.md](docs/experiments/2026-12-22-phase3-transplant-and-distill.md).

---

## Setup

**Requirements:** Python `3.12` via [`uv`](https://docs.astral.sh/uv/), and `bubblewrap` (`bwrap` on `PATH`) for sandboxed Python execution in evals:

```bash
# Debian / Ubuntu
sudo apt install bubblewrap

# Install locked dependencies + dev group
uv sync --group dev

# Run tests
uv run pytest -m "not gpu" -q  # CPU + sandbox tests
uv run pytest -m gpu -q        # CUDA tests
```

> **Ubuntu 24.04 AppArmor note:** If `bwrap` fails with unprivileged user-namespace errors, enable them for local development (`sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0`) or configure an AppArmor profile for `/usr/bin/bwrap`.
>
> **Optional compiled kernels:** `causal_conv1d` and `flash-linear-attention` (`fla`) are **not** installed by default. Farabi detects availability and stamps `"torch-fallback"` into run provenance automatically — never silently assuming compiled kernels.

---

## Quickstart

```bash
# Inspect registered core plugins as JSON
uv run farabi plugins list

# Validate a GraphSpec against the 8 GB floor profile before allocating GPU memory
uv run farabi graph validate \
  --graph configs/graphs/micro-hybrid-deltanet.yaml \
  --profile profiles/8gb-laptop.yaml \
  --mode eval

# Build a small reproducible byte-level corpus from repo source (gitignored under data/)
mkdir -p data
find src/farabi -name '*.py' | sort | xargs cat > data/scratch_corpus.txt

# Run equal-budget scratch comparisons (fp32 avoids pure-bf16 AdamW weight stalls)
uv run farabi bench scratch \
  --graphs configs/graphs/micro-transformer-baseline.yaml,configs/graphs/micro-hybrid-deltanet.yaml \
  --profile profiles/8gb-laptop.yaml \
  --data data/scratch_corpus.txt \
  --steps 100 --minutes 3 --seq-len 128 --batch-size 16 --seed 0 \
  --device cuda --precision fp32 \
  --out reports/scratch-compare.json

# Transplant a Qwen2/Llama donor and verify full + decode logit parity
# (downloads Qwen/Qwen2.5-0.5B-Instruct on first run, ~1 GB bf16; add --local-files-only when already cached)
uv run farabi transplant \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --profile profiles/8gb-laptop.yaml \
  --precision bf16 --placement cuda:0 \
  --license apache-2.0 \
  --out reports/qwen25-05b-bf16 \
  --verify-parity --prompt-count 8

# Distill one attention block into gated_deltanet offline from cached activations
# (--tokenizer reads from the local HF cache populated by the transplant step above)
uv run farabi distill node \
  --package reports/qwen25-05b-bf16 \
  --profile profiles/8gb-laptop.yaml \
  --node attn_12 --plugin gated_deltanet --kind mixer \
  --plugin-config '{"d_model":896,"n_heads":14,"head_dim":64}' \
  --data data/scratch_corpus.txt \
  --tokenizer Qwen/Qwen2.5-0.5B-Instruct \
  --steps 100 --seq-len 64 --batch-size 4 --device cuda \
  --cache-dir reports/cache-attn12 \
  --out reports/attn12-deltanet.safetensors

# Render experiment leaderboard
uv run farabi leaderboard
```

---

## Roadmap

- **Next — Phase 4:** `ml_workflow` benchmark suite inside a dedicated `ml_bwrap` sandbox (leaving stdlib `sandbox` untouched), minimal graph-agnostic local agent loop (`farabi.agent`) + HF-free `GraphGenerator`, and portable `farabi export` hardware re-targeting.
- **Post-beta (`v0.2+`):** Rung 3 end-to-end LoRA/QLoRA healing after block replacement, optional compiled `[kernels]` (`fla`, `causal_conv1d`), additional donor families, and **Phase 5** visual graph frontend (separate spec).
