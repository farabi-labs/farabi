# Farabi — Modular Core Architecture & Mission Reset

Date: 2026-12-21
Status: approved (2026-12-21)
Supersedes: framing and non-goals of `docs/superpowers/specs/2026-11-15-farabi-0-design.md` (the lab's `gpu_slot`, `VramMeter`, `hardware_profile`, experiment cards, leaderboard, and `bwrap` sandbox remain)

---

## 1. Intent and the Why

Farabi exists for **sovereign local agentic intelligence**: open-source models and tooling that anyone can inspect, modify at every single core component, and run locally without depending on closed cloud platforms that restrict or revoke agentic capability.

Two convictions drive the project:

1. **The modular core is the primary innovation.** Standard LLM stacks treat the Transformer (`SoftmaxAttention` + dense MLP + fixed sequential stack + static LM head) as an immovable monolith. Farabi turns that assumption upside down: every core component is a cleanly typed, swappable plugin, and standard Transformer parts are merely one baseline configuration among many.
2. **Consumer hardware is the universal floor, not the ceiling.** The owner's 8 GB laptop GPU (RTX 5070 Laptop, 8,151 MiB VRAM, 15.3 GB WSL2 RAM) defines the baseline hardware profile so the widest possible community can reproduce, hack on, and run Farabi. Machines with 16 GB, 24 GB, 48 GB, 80 GB, or multiple GPUs scale up through the exact same core and declarative graph spec via hardware profiles — never separate forks.

The proving ground is **local agentic ML workflows**: inspecting repos and datasets, catching leakage or bugs, fixing training/eval code, profiling memory/throughput, and running disciplined experiments locally.

This is intended to be **revolutionary open-source software** that enables the community faster than existing frameworks. A visual frontend for inspecting, composing, and transforming core graphs is planned as a later project; this design keeps the core contracts, graph schemas, and event streams frontend-ready without building UI now.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals

1. **Non-Transformer-first modular core (`farabi.core`).** Typed, registry-based interfaces for every core primitive (encoder/tokenizer, carried state, sequence mixer, channel mixer, depth schedule, external memory, readout, precision/placement) with a declarative YAML/JSON graph format.
2. **Dual-source graphs.** Populate any compatible graph either **from scratch** (micro architecture research at 10M–150M+ params on the 8 GB floor, larger on bigger profiles) or **by transplanting/distilling weights from open-weights checkpoints** through explicit adapters so capable local ML agents don't have to re-learn Python from zero.
3. **Beyond Attention.** Ship and benchmark genuinely non-standard architectures on the same harness as the Transformer baseline: linear/recurrent/DeltaNet/SSM/conv sequence mixers, weight-shared looping and adaptive-depth halting schedules, sparse/routed/offloaded channel mixers, explicit working/episodic memory, and alternative readouts (uncertainty/halt heads, contrastive/layer-diff heads, grammar-constrained action heads).
4. **Hardware-profiled portability.** Every graph validates memory/placement/precision against a named `HardwareProfile` *before* allocation, and exports as a portable package (graph YAML + safetensors + provenance) that others can re-target to their own machine.
5. **Trustworthy ML-workflow evaluation & provenance.** Repair the DEFCON 1 integrity gaps found on 2026-12-21 and add an agentic ML-workflow evaluation suite inside the hardened sandbox.
6. **Frontend-ready contracts.** Clean, serializable graph schemas, plugin metadata, and structured JSONL run events so a future visual/web frontend sits on top of `farabi` with zero core rewrite.

### Non-Goals (this phase)

- Building the frontend UI itself (separate follow-on spec).
- Training a cloud-frontier-sized foundation model from scratch (larger profiles can scale up, but this phase targets local hardware profiles and micro-to-small scales).
- Multimodal inputs (vision, audio) in core v1.
- A polished end-user chat app; the local agent runtime is a minimal, inspectable tool loop.
- Publishing packages or weights publicly without explicit owner sign-off.

### Anti-Goals (failure even if it "works")

- **Silent Transformer lock-in:** designing `farabi.core` around `past_key_values`, fixed causal residual stacks, or HF model classes such that non-attention, recurrent, branching, or memory-augmented models feel like hacks.
- **Unverifiable or tampered benchmarks:** scoring changes made after inspecting probe outputs without a new git commit and re-run; reports lacking git SHA, dirty flag, raw transcripts, malformed counts, or kernel fallback status.
- **Eval leakage or apples-to-oranges speed comparisons:** overlapping dev/heldout prompts, comparing a model using compiled kernels against one silently falling back to pure PyTorch without labeling it, or comparing modified architectures without equal-VRAM / equal-FLOPs / equal-time baselines.
- **8 GB hardcoding:** baking 8 GB assumptions into modules instead of reading from `HardwareProfile`.
- **Complexity for novelty's sake:** keeping a non-Transformer plugin promoted to "recommended" without beating or matching a clean baseline on a pre-registered metric.

---

## 3. Constraints

Measured baseline machine (2026-11-15 / 2026-12-21):

- **Floor profile (`8gb-laptop`):** NVIDIA GeForce RTX 5070 Laptop GPU (`8,151 MiB` `nvidia-smi` total / `8,123 MiB` PyTorch `total_memory`; `~550 MiB` idle context observed 2026-12-21). Budget is enforced on **total process VRAM** (`reserved_peak_mib + observed_idle_context_mib <= 7,500 MiB`, i.e. `~6,950 MiB` PyTorch reserved cap on this machine) at `>= 8k` context target. Both `reserved_peak_mib` and `total_estimated_mib` are recorded on every run.
- **System RAM / disk:** `15.3 GB` visible to WSL2 (owner may raise to `22 GB` later), `24` CPU threads, `684 GB` free disk.
- **Software stack:** Python `3.12` via `uv`, PyTorch `2.15.0+cu134`, `transformers 5.23.0`, `bitsandbytes 0.50.2`, `bubblewrap` (`bwrap`) required for sandboxed Python execution.
- **Optional acceleration:** `causal_conv1d` and `flash-linear-attention` (`fla`) are **not** currently installed (verified: Qwen3.5-4B silently falls back to reference PyTorch kernels). Kernel availability must be detected and recorded on every run, and never assumed.
- **Single-GPU rule:** On single-GPU profiles, all GPU jobs serialize through `farabi.gpu.queue.gpu_slot`. Multi-GPU profiles are expressed as placement specs, not bypassed locks.
- **Data & licensing:** Openly licensed datasets and locally generated open-weight trajectories only. No closed-platform agent outputs inside training data.
- **Budget guardrails (inherited from prior spec; author's call unless owner changes):** Single GPU jobs >6 h and downloads >30 GB require explicit owner confirmation.

---

## 4. Approaches Considered

| Approach | Summary | Why picked or dropped |
|---|---|---|
| **A. Unified Modular Core + Dual-Source Graphs** *(Chosen)* | Non-Transformer-first `farabi.core` interfaces + declarative graph YAML + `HardwareProfile`s, populated either from scratch (micro architecture lab) or via explicit open-weights donor adapters (local ML agency). | Delivers both the primary innovation (putting Attention upside down via swappable cores) *and* near-term usable local ML-workflow agency. Keeps micro research and transplanted hybrids on one harness and one portable package format. |
| **B. Pure From-Scratch Post-Transformer Lab** | Drop HF donor adapters completely; train only novel architectures from random init. | Purest break from Transformers, but too slow on 8 GB VRAM to deliver strong general ML-workflow agentic capability anytime soon. |
| **C. Decompose-First Surgery Engine** | Refactor only existing open-weights checkpoints into swappable blocks and distill/LoRA-heal them. | Fastest route to a capable local agent, but inherited donor assumptions (tokenizers, causal residual stacks, chat templates) pull architecture thinking back toward standard Transformers. |

**Owner decision:** Approach A, with an explicit open-source community mission and future frontend compatibility.

---

## 5. Architecture

### 5.1 Design Boundary: Non-Transformer-First Core

All core contracts live in `src/farabi/core/` with **zero imports from `transformers` or `bitsandbytes` in the contract layer**. HuggingFace, quantization backends, and donor checkpoint mappers live strictly behind `src/farabi/adapters/` and `src/farabi/backends/`.

```
farabi/
  core/        # Pure PyTorch contracts, registry, graph schema, compiler/validator, execution engine
    state.py       # CoreState (typed dict of arbitrary carried states, not KV tuples)
    contracts.py   # SequenceMixer, ChannelMixer, DepthSchedule, MemoryModule, Readout, Encoder
    registry.py    # Plugin registry with metadata (params, state spec, precisions, backend reqs)
    graph.py       # Declarative GraphSpec (YAML/JSON) <-> runnable ModularModel
    events.py      # Structured JSONL event emitter (frontend-ready)
  plugins/     # Built-in swappable cores (Transformer baseline is just one plugin set)
    mixers/        # softmax_attn, sliding_attn, gated_deltanet/linear_attn, causal_conv, null_mixer
    channels/      # dense_mlp, swiglu, sparse_relu/topk, moe_routed
    depth/         # sequential, damped_loop, adaptive_halt, branch_merge
    memory/        # none, slot_working_memory, retrieval_kv_bank
    readouts/      # linear_lm_head, tied_lm_head, halt_uncertainty_head, constrained_action_head
    encoders/      # byte, bpe_wrapper, action_token
  profiles/    # HardwareProfile YAML + memory/VRAM estimator + pre-flight smoke gate
  adapters/    # Donor checkpoint mappers (HF -> GraphSpec + safetensors) & parity verifiers
  backends/    # Precision & kernel backends (bf16, fp8, int8, nf4, cpu/disk offload, compiled kernel probes)
  train/       # Equal-budget scratch trainer, block-local distiller, adapter healing (LoRA/QLoRA)
  agent/       # Minimal local tool loop (graph-agnostic) for ML workflows
  eval/        # Hardened harness, provenance, transcripts, BFCL/reasoning/sandbox + ml_workflow suite
  cards/       # Pre-registered experiment cards & generated leaderboard (existing, extended)
  gpu/         # gpu_slot, VramMeter, hardware_profile (existing, kept)
```

*(Builder proposal: exact submodule names above are a starting layout; the strict dependency rule `core/` does not import `transformers`/`bitsandbytes` is the invariant.)*

### 5.2 Core Contracts (`farabi.core`)

Every trainable or runnable component is a plugin registered with structured metadata (`name`, `kind`, `version`, `capabilities`, `kernel_reqs`, `supported_precisions`, `param_formula`, `state_spec`) so both the validator and a future frontend can inspect it without executing forward passes.

1. **`CoreState` & Dual-Mode Execution (Owner decision: dual-mode from day 1)**
   - Every core contract uses one dual-mode signature: `forward(x, state, ctx) -> tuple[Tensor, NodeState]`, where `state=None` executes full-sequence parallel training (autograd) and a `CoreState` object executes stateful cached incremental decode (`step()` / `generate()`), with consistent causal/padding masks and position/RoPE handling.
   - `CoreState` is a structured container keyed by node ID (`states: dict[str, Any]`) plus execution metadata (`step`, `positions`, `attention_mask`, `halt_probs`, `aux_losses`).
   - Allows any node to carry KV tensors, fixed-size recurrent matrices (DeltaNet/SSM), conv ring buffers, external memory slots, or `None` — simultaneously in the same hybrid graph.
   - Exposes `detach()`, `slice_batch()`, `memory_bytes()`, and `reset()`.
   - In Phase 1–2, `softmax_attn` and recurrent/conv mixers ship with both full-sequence forward and cached incremental decode tested for parity (no PagedAttention or continuous batching yet).

2. **`Encoder` / `Decoder`**
   - Maps raw input (bytes, token IDs, or structured action tokens) into `(hidden, CoreState)` and defines the vocabulary/action space.
   - Byte-level (`vocab=256`, existing micro-bench) and BPE/HF-tokenizer wrappers share the same interface.

3. **`SequenceMixer`**
   - `forward(x, state, ctx) -> tuple[Tensor, NodeState]`
   - Covers softmax causal attention, sliding-window/sink attention, linear/Gated DeltaNet/SSM recurrence, causal depthwise conv, cross-attention into external memory, and `null_mixer` (identity/skip).
   - Must declare its state scaling law (`O(1)` recurrent vs. `O(T)` KV vs. `O(W)` window) so the hardware-profile estimator can check context-length feasibility before running.

4. **`ChannelMixer`**
   - `forward(x, state, ctx) -> tuple[Tensor, NodeState]`
   - Covers dense GELU/SwiGLU MLP, magnitude-sparse/Top-K activation MLP, Mixture-of-Experts (routed, returning load-balance `aux_loss` inside `ctx`/`CoreState`), and paged/offloaded expert banks (RAM/disk placement via `PlacementSpec`).

5. **`DepthSchedule`**
   - Executes a declarative list/DAG of named nodes rather than hardcoding `for layer in self.layers`.
   - Built-in schedules:
     - `sequential`: standard layer-by-layer pass.
     - `damped_loop`: re-runs a node window `K` times with configurable damping/residual scaling and explicit cache policy (`first`, `last`, or `per_loop`) for stateful mixers.
     - `adaptive_halt`: evaluates a `halt_head` or uncertainty signal per step/token to decide whether to run another iteration or exit early (up to `max_loops`).
     - `branch_merge`: parallel branches (e.g., local conv + global memory) combined by learned gate or residual sum.
   - Weight sharing is explicit in the graph (`node_id` referenced multiple times), so `count_params()` counts distinct weights once.

6. **`MemoryModule`** *(optional node)*
   - Decoupled persistent or per-episode read/write memory (`read(query, mem_state)`, `write(key, val, mem_state)`). Enables architectures that store working repo/experiment context outside the token window and outside frozen weights.

7. **`Readout`**
   - Maps final (or intermediate) hidden states into typed outputs: standard logits (tied or untied), auxiliary `halt`/`uncertainty` logits (feeding `DepthSchedule`), contrastive/layer-diff logits, or constrained/structured tool-action masks.
   - Supports `logits_to_keep` / last-position-only computation to avoid multi-GiB full-sequence logit allocations at long context.

8. **`PrecisionSpec` & `PlacementSpec`** *(owner decision: full schema + fail-loud validator in Phase 1)*
   - Precision has **no hidden default**; every graph explicitly names per-node or tier precision (`bf16`, `fp32`, `fp8`, `int8`, `nf4`, etc.) and placement (`cuda:0`, `cpu`, `disk-paged`).
   - Mixed-precision hybrids (e.g., attention/embeddings in `bf16`, routed MLPs in `nf4` or `cpu`) are first-class YAML fields in the schema and validator from Phase 1.
   - **Live backend scope for Phase 1–3:** `bf16`/`fp32` (scratch training, inference, and offline activation-cached block distillation) + `nf4` inference + `cpu` offload. Unimplemented `(precision, placement, mode)` tuples (e.g., live `fp8`, `int8`, `disk-paged`, or mixed-precision autograd across quantized nodes) **fail loudly during graph validation** until added as focused backend modules.

### 5.3 Declarative Graph Format (`GraphSpec`)

Every model is defined by a versioned YAML/JSON `GraphSpec`:

- `schema_version`, `id`, `description`, `license`, `origin` (`scratch` | `transplant` | `distilled`).
- `encoder`, `nodes` (map of `node_id -> {plugin, config, precision, placement}`), `depth_schedule`, `memory`, `readouts`.
- `source_weights` (optional safetensors shard refs + adapter provenance).
- `target_profile` (e.g., `8gb-laptop`).

Validation rules (run before allocating GPU memory):
- Every referenced plugin exists and accepts its `config`.
- Every `node_id` in `depth_schedule` resolves; shapes match across edges (including `branch_merge` and `damped_loop`).
- Estimated weights + state at target context + transient activations fit within the chosen `HardwareProfile` (or fail loudly with a per-component memory breakdown).
- Missing optional compiled kernels (e.g., `fla`, `causal_conv1d`) emit explicit structured warnings and are stamped into provenance — never silently ignored.

*(Future frontend fit: this YAML/JSON schema IS the node-graph data model. A future UI can render, edit, validate, diff, and export `GraphSpec` files directly.)*

### 5.4 Hardware Profiles

YAML files under `profiles/`:

- **`8gb-laptop.yaml` (universal floor):** `vram_total_mib: 8151` (`torch_usable_mib: 8123`), `idle_context_mib: 550` (measured default; overridden when measured live), `vram_budget_mib: 7500` enforced on **total process VRAM** (`reserved_peak + idle_context`), `ram_gb: 15.3`, `target_context: 8192`, `allow_cpu_offload: true` (flagged explicitly in eval reports when used so "fits in 8 GB VRAM" vs "8 GB VRAM + RAM offload" are never conflated).
- **Template profiles (not yet measured on hardware):** `16gb-consumer.yaml`, `24gb-workstation.yaml`, `48gb-gpu.yaml`, `80gb-h100.yaml`, `multi-gpu-template.yaml`.
- Every run records the *actual* measured `hardware_profile()` alongside the *declared* target profile.

### 5.5 Dual-Source Weight Population

1. **Scratch path (`origin: scratch`):**
   - Extends `farabi.micro` into a general equal-budget trainer driven by `GraphSpec` (any encoder, any mixer/channel/depth/memory/readout).
   - Supports byte-level (`enwik8` / `PG-19` slice / code bytes) and BPE/action-token corpora.
   - Records `val_loss`, `params` (distinct + active per token), FLOPs estimate, peak VRAM, tokens/s, steps, and wall/monotonic time.
   - Mandatory **1-batch pre-flight smoke gate** checking shapes, dtypes, device placement, finite loss, and train/val split isolation before any multi-minute run.

2. **Transplant & distill path (`origin: transplant` / `distilled`):**
   - Explicit adapter modules under `farabi.adapters/` map an open-weights HF checkpoint into a `GraphSpec` + safetensors package (starting with pure `LlamaForCausalLM`, e.g. `Qwen/Qwen2.5-0.5B-Instruct` for fast smoke tests and `openbmb/MiniCPM5-2B` as a candidate 2.5B donor, plus a later `Qwen3.5` hybrid adapter).
   - **Parity gate (mandatory before any surgery):** verify the transplanted `ModularModel` matches the source HF model's logits (within dtype tolerance) on a fixed test prompt set.
   - **Staged modification ladder (retained from prior spec):**
     - Rung 1: inference-only probes (minutes, frozen weights).
     - Rung 2: block-local distillation (train one replaced node at a time to match the original node's output; fits on 8 GB).
     - Rung 3: adapter healing (LoRA/QLoRA on open-licensed ML-workflow trajectories).

3. **Portable export:** `farabi export` writes a self-contained directory (`graph.yaml`, `model.safetensors` or sharded refs, `provenance.json`, optional tokenizer config, and card summary) so anyone can re-target the graph to a different `HardwareProfile` and run it with `farabi`.

### 5.6 Harness Integrity Reset & ML-Workflow Agent Suite

Every DEFCON 1 finding from the 2026-12-21 audit must be resolved before trusting new numbers:

1. **Mandatory provenance & transcripts in every eval report:**
   - Git SHA, `git_dirty` boolean + diff hash, parser name & version, decoding mode, thinking flag, precision/placement summary, active kernel backends (explicitly flagging pure-PyTorch fallbacks like missing `causal_conv1d`/`fla`), `HardwareProfile`, wall-clock duration **and** monotonic GPU seconds (to catch laptop-suspend gaps), idle CUDA context overhead.
   - Full per-item JSONL transcript artifact: prompt ID, raw output, parsed calls, `malformed` flag, error messages, generated tokens, latency, score.
2. **Parser & scorer cleanup:**
   - Resolve the uncommitted `ast.literal_eval` patch in `src/farabi/eval/formats.py`: revert `ast.literal_eval` from default so `parser_version: "strict-v1"` matches HEAD `8b91131`'s JSON-only parsing (leaving unparseable non-string values as raw strings, **without** Python-literal evaluation). Any Python-literal fallback lives strictly behind an explicit opt-in `"xml-pylit-v1"` flag stamped into provenance and never swapped in post-probe.
   - Fix silent drops of malformed/unclosed `<param>`/`<parameter>` tags so they set `malformed=True`.
   - Separate active tool-call execution from abstention **as sub-metrics under the `toolcall` suite** (`toolcall_exec`, `toolcall_abstention`, plus `toolcall_overall` for continuity) so prose failures can never silently inflate execution accuracy and existing `--suites` / leaderboard schemas remain stable.
   - Make BFCL string normalization configurable and explicitly report `strict` vs `bfcl-loose`.
   - Fix `reasoning.py` extractor fragility (e.g., explicit final-answer tag/line pattern alongside last-number fallback, reporting extractor version).
3. **Eval split hygiene:**
   - Re-split `toolcall.jsonl` by **normalized first user message group hash** so zero prompt families cross `dev`/`heldout` (fixing the 90+ overlapping messages across grouping keys: 91–96 depending on key normalization). **Pin the 200 previously inspected `dev` items to `dev`** so no already-seen item can migrate into `heldout`.
   - Drop the non-irrelevance item with empty `gold` (`live_multiple_1052-79-0`, currently in `dev`).
   - Increase `sandbox.json` from 1 seed to 3 seeds when using stochastic decoding (keep 1 seed labeled explicitly for deterministic greedy, and audit template/prompt overlap between dev and heldout).
   - Label `--limit 200` runs clearly as `screen` — never as full baselines.
   - Existing `baseline-minicpm5-2b-bf16` (`0.76 / 0.835 / 0.915`) is retained only as historical reference, tagged `dirty_tree / unverified_transcripts`.
4. **New suite: `ml_workflow` (the proving ground; owner decision: separate sandbox profile):**
   - Leave the existing stdlib-only `sandbox` suite profile (`RLIMIT_AS=512 MiB`, `RLIMIT_NPROC=0`, 5 s timeout, audit hook blocking `ctypes.dlopen`) and all tests in `tests/eval/sandbox/test_tools.py` **strictly untouched**.
   - Add a **separate `ml_bwrap` sandbox profile** for `ml_workflow`: still unshared namespaces, no network, read-only root/system/venv binds, and writable temp task dir only — with explicit higher `RLIMIT_AS`, timeout, and `RLIMIT_NPROC` caps sized for NumPy and CPU mini-PyTorch, plus its own dedicated confinement tests. Every report states which sandbox profile ran.
   - Tasks are scored by programmatic state/artifact checkers — never vibes:
     - **Data hygiene:** detect duplicate rows, target leakage, or broken train/val/test splits in a small synthetic dataset.
     - **Training debugging:** diagnose and fix real Python/NumPy/mini-PyTorch bugs (shape mismatch, exploding/NaN loss, wrong loss reduction, frozen gradients, eval-mode leakage) and pass a smoke run.
     - **Experiment workflow:** write/update an experiment card/config, run a short CPU/tiny script, compare two runs accurately, and reject a fake/noisy improvement.
     - **Code & profiling:** find the bottleneck or memory leak in a small ML script and verify measured improvement.
   - *(Builder call: start with CPU-safe mini-PyTorch/NumPy tasks so the `ml_workflow` suite runs deterministically and hermetically without competing for the GPU.)*
5. **Controls & comparisons:**
   - Architecture comparisons on scratch micro-models report: **equal distinct params**, **equal active params/token**, **equal training compute (steps/FLOPs)**, and **equal wall-clock**, with paired bootstrap 95% CIs where item-level scores exist.
   - Donor/hybrid comparisons retain **`D-base`**, **`D-tuned`**, and **`D-time`** controls (equal VRAM and equal wall-clock time).

### 5.7 Event Stream & Future Frontend Compatibility

Without building any UI now, `farabi` emits typed, append-only JSONL events (`run_started`, `preflight_result`, `step_metrics`, `eval_item_completed`, `node_profile`, `run_finished`) with schema version tags. All core registries expose `.describe()` returning plain JSON dicts. This means a future visual graph builder / experiment explorer / hardware re-targeter consumes the exact same APIs as the CLI.

---

## 6. Phased Rollout (First Vertical Slices)

Each phase ends with runnable tests, a pre-registered card where GPU time is spent, and clean git provenance:

1. **Phase 0 — Integrity Reset:** Clean up uncommitted `formats.py` state (revert or explicitly formalize behind named mode), add provenance + transcripts + kernel fallback detection to `eval/run.py`, fix XML silent drops, re-split `toolcall.jsonl` leak-free, fix empty-gold item, mark old `0.76` card historical.
2. **Phase 1 — `farabi.core` Foundation:** `CoreState`, contracts, registry, `GraphSpec` YAML schema + validator, `HardwareProfile` (`8gb-laptop` + template profiles) + memory estimator, `events.py`, and the **baseline Transformer plugin set** (`softmax_attn`, `dense_mlp`/`swiglu`, `sequential`, `tied_lm_head`). All existing `micro` capabilities run through `GraphSpec`.
3. **Phase 2 — First Post-Transformer Plugins (Scratch Proof):** Add non-Transformer cores (e.g., `causal_conv` + `gated_deltanet`/linear attention mixer, `sparse_topk` and `moe_routed` channels, `damped_loop` and `adaptive_halt` depth schedules, `slot_working_memory`, `halt_uncertainty_head`). Run equal-budget scratch comparisons against the Transformer baseline on `8gb-laptop`.
4. **Phase 3 — Donor Transplant Adapter & Parity Gate:** Implement `farabi.adapters` for `LlamaForCausalLM` (smoke-tested on `Qwen2.5-0.5B-Instruct`, then candidate donor such as `MiniCPM5-2B`) with strict logit-parity verification before any core swap, plus block-local distillation onto at least one non-attention or looped plugin.
5. **Phase 4 — `ml_workflow` Suite & Local Agent Packaging:** Add the deterministic ML-workflow benchmark suite, minimal graph-agnostic local agent loop, and `farabi export` portable graph packaging + hardware re-targeting verification.
6. **Phase 5 — Frontend (future, separate spec):** Visual graph composer, plugin inspector, hardware slider, live event dashboard.

---

## 7. Open Decisions Left to the Builder (Author's Calls Unless Overruled)

- Exact PyTorch implementation details of linear/DeltaNet fallback vs. optional `fla`/`causal_conv1d` kernel dispatch (must pass unit tests on CPU and CUDA fallback, and accurately report active backend).
- Initial micro-bench corpus choice (`enwik8` vs. Apache-2.0 `PG-19` slice vs. open-licensed ML code slice) — author's pick: keep byte-level support for `enwik8`/PG-19 AND support a small open-licensed Python/ML-code slice so early scratch benchmarks reflect structured code as well as natural text.
- Exact CLI command names (`farabi graph validate`, `farabi run`, `farabi export`, `farabi transplant`, `farabi eval`, `farabi leaderboard`).
- Exact `ml_bwrap` numeric caps (memory, timeout, nproc) tuned to import NumPy/CPU PyTorch hermetically while keeping unshared namespaces, no network, and read-only library binds.
- Exact `strict-v1` handling when an XML param value is invalid JSON on a typed non-string field (HEAD `8b91131` leaves it as raw string; builder confirms tests match).
- Whether to install `causal_conv1d` / `fla` wheels inside `uv` once Phase 2/3 benchmarks hybrid DeltaNet models (must verify CUDA 13.4 / PyTorch 2.15 compatibility cleanly and isolate optional dependency group `[kernels]`).
- Specific initial list of donor models beyond `Qwen2.5-0.5B-Instruct` (smoke) and `MiniCPM5-2B` / `Qwen3.5-4B` (candidates).
- Exact license string for the Farabi repo itself (needs owner sign-off before public release).

---

## 8. Key Risks

- **Scope creep before proving one core swap works:** Mitigated by strict vertical slicing — Phase 1 lands `GraphSpec` + baseline parity before Phase 2 builds novel mixers, and Phase 3 gates surgery on logit parity.
- **Hidden Transformer assumptions in `adapters/` leaking into `core/`:** Mitigated by enforcing zero `transformers`/`bitsandbytes` imports inside `src/farabi/core/`.
- **Slow pure-PyTorch reference kernels misleading architecture rankings:** Mitigated by labeling kernel backends in provenance and always reporting FLOPs/params alongside wall-clock tok/s.
- **Small scratch models looking weak on `ml_workflow`:** Expected and honest — scratch micro-models test *architectural efficiency* (loss/accuracy per param/FLOP/VRAM), while transplanted/distilled graphs test *real end-to-end local ML agency* until larger profiles/data runs close the gap.
- **Local WSL2 RAM (15.3 GB) & suspend timing:** Mitigated by memory pre-flight checks, streaming safetensors loading in adapters, and recording both wall-clock and monotonic time.
