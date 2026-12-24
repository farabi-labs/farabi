# Phase 4: `ml_workflow` Suite (`ml_bwrap`), Minimal Local Agent Loop & Portable Export Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended, batched to save quota) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver Farabi's local ML-workflow proving ground (`ml_workflow` suite inside a dedicated `ml_bwrap` sandbox leaving stdlib `sandbox` strictly untouched), a minimal graph-agnostic local agent loop (`farabi.agent`) compatible with both HF and `ModularModel` packages, and portable `farabi export` packaging with hardware-profile re-targeting.

**Architecture:** `src/farabi/eval/ml_workflow/` isolates the NumPy/CPU-PyTorch `ml_bwrap` sandbox (`MLSandbox`) and 4 seeded task families behind programmatic checkers, wired into `eval/run.py` as an explicit opt-in suite (`sandbox_profile: "ml_bwrap"`). `src/farabi/agent/` provides a small `Generator`-agnostic tool loop emitting schema-v1 JSONL events plus a `GraphGenerator` wrapper running exported packages without `transformers`. `src/farabi/adapters/export.py` generalizes package export and re-targets `graph.yaml` + `model.safetensors` + `provenance.json` + `card_summary.md` to any `HardwareProfile`.

**Tech Stack:** Python 3.12 (`uv`), PyTorch `2.15.0+cu134` (CPU-only inside `ml_bwrap`), NumPy, `bubblewrap` (`bwrap`), `safetensors 0.8.0`, `pyyaml`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-21-farabi-modular-core-design.md` (§5.1, §5.5.3, §5.6.4, §5.7, §6 Phase 4, §7)

## Global Constraints

- **Leave `src/farabi/eval/sandbox/tools.py` and `tests/eval/sandbox/test_tools.py` strictly untouched.** Stdlib `sandbox` profile (`RLIMIT_AS=512 MiB`, `RLIMIT_NPROC=0`, 5 s timeout, blocks `ctypes.dlopen`) must not be weakened.
- Zero imports from `transformers` or `bitsandbytes` inside `src/farabi/{core,plugins,profiles,train,bench,agent}/` and `src/farabi/adapters/{package,parity,export}.py`.
- All GPU jobs serialize through `farabi.gpu.queue.gpu_slot` and measure VRAM via `VramMeter` (`reserved_peak_mib + idle_context_mib <= 7,500 MiB` on `8gb-laptop`).
- `ml_workflow` runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""` inside `ml_bwrap`) for deterministic, hermetic scoring without GPU contention.
- Never stage or commit untracked legacy files (`experiments/baseline-*`, `experiments/measure-*`, `reports/`, `scripts/*`, `data/`).
- No downloads >30 GB or GPU jobs >6 h; reuse locally cached `Qwen/Qwen2.5-0.5B-Instruct` (`--local-files-only`).
- Pre-registered experiment card before any GPU measurement run; PR + Greptile review before merging to `main`.

## Review Focus

1. **`ml_bwrap` sandbox escape / network / CUDA leakage:** Even though `ctypes.dlopen` must be allowed for NumPy/PyTorch `.so` loading, `bwrap --unshare-all` must still enforce no network, read-only host/venv binds, writable task root only, empty sanitized env with `CUDA_VISIBLE_DEVICES=""`, and killed process groups on timeout (pinned in Task 2).
2. **`ml_bwrap` resource caps vs real NumPy + CPU PyTorch import:** Too-tight `RLIMIT_AS` or `RLIMIT_NPROC=0` breaks `import numpy, torch` via virtual memory reservations or OpenBLAS threads, while unbounded caps invite DoS. Task 2 tunes and pins exact measured caps with tests executing real `import numpy, torch` + tensor ops inside `bwrap`.
3. **Train/heldout task leakage & brittle checkers in `ml_workflow`:** Seeds `0..999` (`dev`) vs `1000+` (`heldout`) must generate disjoint scenarios; checkers inspect only sandbox artifacts/state (and script exit output), never transcripts (pinned in Task 3).
4. **`farabi export` silent precision/profile mismatch or unverified export:** Re-targeting a package to a smaller profile or unsupported `(precision, placement)` tuple must fail loudly before writing output, and exporting must preserve `parity_passed` honestly without stripping provenance (pinned in Task 5).
5. **Phase 3 parked hardening gaps:** `_distill_node` late CLI validation, `distill_node_local` 1× vs 4× student VRAM pre-check, `fp16` post-cast finiteness check, and CPU self-tied `save_file` clone (pinned in Task 1).

---

## File Map

| Path | Responsibility |
|---|---|
| `src/farabi/cli.py` | Task 1: pre-validate `_distill_node` args before loading donor; Task 5: add `farabi export`; Task 4: add `farabi agent run`. |
| `src/farabi/train/distill.py` | Task 1: 4× weights + idle VRAM pre-check, post-cast finiteness check for `fp16` cache, clone CPU tensors before `save_file`. |
| `src/farabi/eval/ml_workflow/__init__.py` | Exports `MLSandbox`, `ML_SANDBOX_PROFILE`, `generate_ml_tasks`, `ML_FAMILIES`. |
| `src/farabi/eval/ml_workflow/sandbox.py` | Separate `ml_bwrap` sandbox profile (`RLIMIT_AS`, `RLIMIT_NPROC`, timeout, read-only venv bind, `CUDA_VISIBLE_DEVICES=""`, network/socket/write-outside-root guard). |
| `src/farabi/eval/ml_workflow/tasks.py` | 4 seeded programmatic ML-workflow task families (`data_hygiene`, `train_debug`, `exp_workflow`, `profile_opt`). |
| `src/farabi/eval/run.py` | Wire optional `ml_workflow` suite (`sandbox_profile="ml_bwrap"` stamped into provenance), keeping default `--suites toolcall,sandbox,reasoning` unchanged. |
| `src/farabi/agent/__init__.py` | Exports `AgentConfig`, `AgentRunResult`, `run_agent`, `GraphGenerator`. |
| `src/farabi/agent/loop.py` | Minimal graph-agnostic tool loop accepting any `Generator` + `Sandbox`/`MLSandbox`, emitting schema-v1 JSONL events via `EventEmitter`. |
| `src/farabi/agent/graph_gen.py` | Minimal HF-free `Generator` wrapper over an exported `ModularModel` package + user-provided `encode`/`decode` callables (zero `transformers` imports). |
| `src/farabi/adapters/export.py` | HF-free `export_graph_package(...)` writing self-contained portable directory (`graph.yaml`, `model.safetensors`, `provenance.json`, `card_summary.md`, optional tokenizer files) with hardware re-targeting validation. |
| `tests/core/test_isolation.py` | Extend `ISOLATED_SUBDIRS` to include `"agent"`; assert `adapters/{package,parity,export}.py` stay HF-free. |
| `experiments/phase4-ml-workflow-qwen25-05b/card.yaml` | Pre-registered card for bounded `ml_workflow` smoke eval on `Qwen/Qwen2.5-0.5B-Instruct`. |
| `docs/experiments/2026-12-23-phase4-export-and-ml-workflow.md` | Export re-targeting proof + bounded `ml_workflow` smoke report. |

---

### Task 1: Phase 3 Parked Hardening Cleanups

**Files:**
- Modify: `src/farabi/train/distill.py`
- Modify: `src/farabi/cli.py` (`_distill_node`)
- Test: `tests/train/test_distill.py`, `tests/adapters/test_cli_transplant.py`

**Interfaces:**
- Consumes existing `distill_node_local`, `cache_node_activations`, `_distill_node`.

- [ ] **Step 1: Write failing tests**
  - `test_cache_node_activations_rejects_fp16_cast_overflow`: activation value `1e5` with `cache_dtype="fp16"` raises `FloatingPointError` (caught post-cast instead of saving `inf`).
  - `test_distill_node_local_vram_precheck_accounts_for_adamw_overhead`: student with `weights_mib=2000.0` (4× = `8000` + idle > `7500`) fails pre-check on `cuda` before allocation.
  - `test_cli_distill_node_validates_args_before_loading_donor`: bad `--steps 0` or invalid `--plugin` fails before `load_graph_package` is called (monkeypatched to raise `AssertionError`).
- [ ] **Step 2: Run targeted tests to verify failure**
  - Run: `uv run pytest tests/train/test_distill.py tests/adapters/test_cli_transplant.py -k "fp16_cast_overflow or adamw_overhead or validates_args_before" -v`
  - Expected: FAIL.
- [ ] **Step 3: Implement minimal fixes**
  - `distill.py`: cast tensor to `cache_dtype` before finiteness check; update CUDA pre-check to `4.0 * weights_mib + profile.idle_context_mib > profile.vram_budget_mib` (weights + grads + AdamW `m`/`v`); clone CPU tensors (`v.detach().cpu().clone(memory_format=torch.contiguous_format)`) before `save_file`.
  - `cli.py`: validate `args.steps > 0`, `args.lr > 0`, `args.cosine_weight >= 0`, `args.max_minutes > 0`, `args.device`, `args.node in spec.nodes`, and `REGISTRY.get(args.kind, args.plugin)` (plus `json.JSONDecodeError` handling and `torch.device(p)` check) before calling `load_graph_package` / `_run_cache()`.
- [ ] **Step 4: Run tests to verify pass**
  - Run: `uv run pytest tests/train/test_distill.py tests/adapters/test_cli_transplant.py -q`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git commit -m "fix(train,cli): close Phase 3 parked hardening minors for distill prechecks and fp16 cache"`

---

### Task 2: Separate `ml_bwrap` Sandbox Profile (`MLSandbox`)

**Files:**
- Create: `src/farabi/eval/ml_workflow/__init__.py`
- Create: `src/farabi/eval/ml_workflow/sandbox.py`
- Test: `tests/eval/ml_workflow/test_ml_sandbox.py`

**Interfaces:**
- Produces:
  - `ML_SANDBOX_PROFILE = "ml_bwrap"`
  - `MLSandbox(root: Path, *, timeout_s: int = 30, memory_bytes: int = 4 * 1024**3, file_bytes: int = 50 * 1024**2, max_procs: int = 32)` (same `schemas()`, `invalid(call)`, `call(call)`, `read_file`, `write_file`, `list_files`, `run_python` interface as `Sandbox` so `farabi.agent` works seamlessly with either!).
  - **Confinement:** `bwrap --unshare-all --die-with-parent --dev /dev`, read-only binds for `/usr`, `sys.base_prefix`, `sys.prefix` (venv site-packages, read-only!), standard `/bin`,`/lib`,`/lib64` symlinks/binds, read-write bind for `self.root` only, `--remount-ro /`, `--chdir <root>`. Env holds ONLY `PATH`, `HOME=<root>`, `LC_ALL=C.UTF-8`, `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `TORCH_NUM_THREADS=1`, `TMPDIR=<root>`. Audit hook blocks sockets, subprocess spawning, and writes outside `root`, while allowing `ctypes.dlopen` for NumPy/PyTorch `.so` loading. Tune `memory_bytes` / `max_procs` empirically on host if `import numpy, torch` requires more virtual address space/threads (document exact measured floor in module docstring).

- [ ] **Step 1: Write failing tests in `tests/eval/ml_workflow/test_ml_sandbox.py`**
  - `test_ml_sandbox_imports_numpy_and_torch_cpu_hermetically`: runs `import numpy as np, torch; print(np.arange(4).sum(), torch.cuda.is_available(), torch.ones(2,2).sum().item())` inside `MLSandbox` and asserts `6 False 4.0` (CUDA hidden!).
  - `test_ml_sandbox_blocks_network_and_host_writes`: asserts `socket.create_connection` fails, writing `/tmp/escape.txt` or `../escape.txt` fails, reading outside `root` fails, and `bwrap` missing refuses cleanly.
  - `test_ml_sandbox_enforces_path_traversal_and_timeout`: tests symlink escape refusal, absolute path refusal, and `while True: pass` killed after timeout (use short `timeout_s=2` in test).
  - `test_stdlib_sandbox_remains_strictly_untouched`: verifies `git diff` / direct constants of `src/farabi/eval/sandbox/tools.py` (`PYTHON_MEMORY_BYTES == 512 * 1024**2`, `PYTHON_TIMEOUT_S == 5`).
- [ ] **Step 2: Run tests to verify failure**
  - Run: `uv run pytest tests/eval/ml_workflow/test_ml_sandbox.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `src/farabi/eval/ml_workflow/{__init__,sandbox}.py`**
- [ ] **Step 4: Run tests on host (`BypassSandbox: true` for `bwrap`)**
  - Run: `uv run pytest tests/eval/ml_workflow/test_ml_sandbox.py tests/eval/sandbox/test_tools.py -q`
  - Expected: PASS (both `ml_bwrap` and untouched stdlib `sandbox` green!).
- [ ] **Step 5: Commit**
  - `git commit -m "feat(eval): add separate ml_bwrap sandbox profile for CPU NumPy/PyTorch workflows"`

---

### Task 3: `ml_workflow` Task Families & Harness Wiring

**Files:**
- Create: `src/farabi/eval/ml_workflow/tasks.py`
- Modify: `src/farabi/eval/ml_workflow/__init__.py`
- Modify: `src/farabi/eval/run.py` (add `"ml_workflow"` to `SUITES`, keep default `--suites` unchanged, stamp `sandbox_profile="ml_bwrap"` when `ml_workflow` runs; record distinct `sandbox_profiles` dict if both `sandbox` and `ml_workflow` run together)
- Test: `tests/eval/ml_workflow/test_ml_tasks.py`

**Interfaces:**
- Produces:
  - `ML_FAMILIES = ("data_hygiene", "train_debug", "exp_workflow", "profile_opt")`
  - `ML_HELDOUT_FROM_SEED = 1000`
  - `generate_ml_tasks(seed: int, n: int) -> list[MLTask]` (`id`, `family`, `prompt`, `setup(sb: MLSandbox)`, `check(sb: MLSandbox, answer: str) -> bool`, `min_steps`).
  - Task families (programmatic checkers inspecting sandbox files/outputs only, never transcripts):
    1. `data_hygiene`: synthetic `dataset.csv` containing exact duplicates and/or train/val ID overlap or target leakage column -> agent writes `clean_report.json` with exact leaked column / duplicate count / overlap IDs and clean disjoint split files.
    2. `train_debug`: broken mini-PyTorch CPU script `train.py` (e.g., wrong loss reduction, detached grad / missing `zero_grad`, shape transpose bug, or `eval()` mode leakage) -> checker re-runs `python train.py` inside `MLSandbox` verifying finite decreasing loss, non-zero grads, and exact output sentinel.
    3. `exp_workflow`: two `cards/*.yaml` + `logs/*.json` with noisy/baseline runs -> agent writes `decision.json` (`winner_id`, `delta`, `accept: bool`) rejecting a fake/within-noise gain or picking the verified winner.
    4. `profile_opt`: slow/leaky script `work.py` (e.g., retaining computation graph tensors in a list or quadratic nested Python loop over NumPy array) -> agent optimizes `work.py` and checker verifies exact numerical equivalence + measured speedup/memory improvement inside `MLSandbox`.

- [ ] **Step 1: Write failing tests in `tests/eval/ml_workflow/test_ml_tasks.py`**
  - `test_generate_ml_tasks_dev_and_heldout_disjoint`: generates 12 dev (`seed=0`) and 12 heldout (`seed=1000`) tasks; asserts IDs, families, and prompts are strictly disjoint.
  - `test_each_ml_family_reference_solution_passes_and_noop_fails`: for all 4 families, asserts initial unmodified sandbox fails `check()`, and a known-good reference solution passes `check()` (executed inside `MLSandbox` on host!).
  - `test_eval_run_supports_ml_workflow_suite_and_records_ml_bwrap_provenance`: runs `farabi.eval.run.run_eval` with `FakeGenerator` on `suites=["ml_workflow"]` with a temp `ml_workflow.json` (`{"n_tasks": 4, "seeds": [0]}`), checking report `means["ml_workflow"]` and `provenance["sandbox_profile"] == "ml_bwrap"`.
- [ ] **Step 2: Run tests to verify failure**
  - Run: `uv run pytest tests/eval/ml_workflow/test_ml_tasks.py -v`
  - Expected: FAIL.
- [ ] **Step 3: Implement `src/farabi/eval/ml_workflow/tasks.py` and wire `"ml_workflow"` into `src/farabi/eval/run.py`**
- [ ] **Step 4: Run tests on host (`BypassSandbox: true` for `bwrap`)**
  - Run: `uv run pytest tests/eval/ml_workflow/ tests/eval/test_run.py tests/eval/test_run_records.py -q`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git commit -m "feat(eval): add seeded ml_workflow benchmark suite wired with ml_bwrap provenance"`

---

### Task 4: Minimal Graph-Agnostic Local Agent Loop (`src/farabi/agent/`)

**Files:**
- Create: `src/farabi/agent/__init__.py`
- Create: `src/farabi/agent/loop.py`
- Create: `src/farabi/agent/graph_gen.py`
- Modify: `src/farabi/core/events.py` (only if needed — confirm existing `EventEmitter` accepts agent event names cleanly!)
- Modify: `tests/core/test_isolation.py` (add `"agent"` to `ISOLATED_SUBDIRS` and assert `adapters/{package,parity,export}.py` have zero HF/bnb imports)
- Test: `tests/agent/test_agent_loop.py`

**Interfaces:**
- Produces:
  - `@dataclass class AgentConfig`: `max_steps: int = 12`, `max_new_tokens: int = 512`, `seed: int = 0`, `system_prompt: str = ...`.
  - `@dataclass class AgentRunResult`: `final_answer: str | None`, `success: bool | None`, `steps: int`, `malformed_calls: int`, `seconds: float`, `turns: list[dict[str, Any]]`.
  - `run_agent(gen: Generator, sandbox: Sandbox | MLSandbox, prompt: str, *, cfg: AgentConfig | None = None, checker: Callable[[Any, str], bool] | None = None, events_path: Path | None = None) -> AgentRunResult` (works identically with any `Generator` and any sandbox exposing `schemas()`, `invalid(call)`, `call(call)`; emits `agent_started`, `agent_turn`, `agent_finished` via `EventEmitter` schema v1).
  - `GraphGenerator(model: ModularModel, *, encode: Callable[[str], list[int]], decode: Callable[[list[int]], str], name: str = "graph-model", parser_mode: str = "strict-v1", eos_token_id: int | None = None)` — pure-PyTorch greedy KV-cached generator using `CoreState` (`ExecContext(mode="decode")`) implementing the `Generator` protocol with ZERO `transformers` imports!

- [ ] **Step 1: Write failing tests in `tests/agent/test_agent_loop.py`**
  - `test_run_agent_executes_tools_and_emits_schema_v1_events`: uses a scripted `FakeGenerator` calling `write_file` then answering cleanly inside `MLSandbox`; asserts `AgentRunResult.success is True`, `steps == 2`, `malformed_calls == 0`, and valid schema-v1 JSONL events (`agent_started`, `agent_turn`, `agent_finished`).
  - `test_run_agent_handles_malformed_and_max_steps`: verifies malformed JSON increments `malformed_calls` and reaching `max_steps` returns `final_answer is None, success is False`.
  - `test_graph_generator_runs_dual_mode_decode_without_transformers`: builds a tiny `ModularModel` (`token_embed` + `rope_attn` + `rms_swiglu` + `rms_lm_head`), wraps in `GraphGenerator` with simple byte `encode`/`decode`, runs `generate(...)` returning `GenResult`, and verifies `CoreState` greedy output matches manual token-by-token argmax.
  - `test_agent_package_has_no_hf_imports`: covered by extended `tests/core/test_isolation.py`.
- [ ] **Step 2: Run tests to verify failure**
  - Run: `uv run pytest tests/agent/test_agent_loop.py -v`
  - Expected: FAIL.
- [ ] **Step 3: Implement `src/farabi/agent/{__init__,loop,graph_gen}.py` and extend `tests/core/test_isolation.py`**
- [ ] **Step 4: Run tests**
  - Run: `uv run pytest tests/agent/ tests/core/test_isolation.py -q`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git commit -m "feat(agent): add graph-agnostic local agent loop and HF-free GraphGenerator"`

---

### Task 5: Portable `farabi export` & Hardware Re-Targeting (`src/farabi/adapters/export.py` + CLI)

**Files:**
- Create: `src/farabi/adapters/export.py`
- Modify: `src/farabi/adapters/__init__.py`
- Modify: `src/farabi/cli.py` (add `farabi export` and minimal `farabi agent run`)
- Test: `tests/adapters/test_export.py`

**Interfaces:**
- Produces:
  - `export_graph_package(src_dir: Path, *, out_dir: Path, target_profile: HardwareProfile, precision: str | None = None, placement: str | None = None, extra_files: Sequence[Path] = ()) -> Path` (**HF-free!** Loads `graph.yaml` + `model.safetensors` + optional `provenance.json`, updates `target_profile` and optional uniform `precision`/`placement` — preserving `source_weights`, `parity_passed`, `donor_id`, and recording `exported_from_profile`, `retargeted_to_profile`, `git_sha`, `git_dirty` in `provenance.json`! — validates against `target_profile` **before** writing output, casts weights on CPU if `precision` changes, writes `graph.yaml`, `model.safetensors`, `provenance.json`, `card_summary.md`, and copies any `tokenizer*` files present in `src_dir` or `extra_files`).
  - CLI `farabi export --package <dir> --profile <yaml> --out <dir> [--precision {bf16,fp32}] [--placement <str>] [--copy-tokenizer-from <hf_id>]` (lazy-imports `transformers` ONLY when `--copy-tokenizer-from` is passed!).
  - CLI `farabi agent run --model <hf_id> --precision {bf16,8bit,4bit} --prompt <text> [--sandbox {stdlib,ml}] [--max-steps 12] [--events <jsonl>] [--local-files-only]`.

- [ ] **Step 1: Write failing tests in `tests/adapters/test_export.py`**
  - `test_export_graph_package_retargets_profile_and_loads_without_hf`: exports a tiny `8gb-laptop` package to `16gb-consumer.yaml` and `cpu`, verifies `graph.yaml`, `model.safetensors`, `provenance.json`, `card_summary.md` all exist, `target_profile` updated, `parity_passed` preserved accurately (not forged `True` when source was `False`!), and `load_graph_package` loads the re-targeted package cleanly.
  - `test_export_graph_package_rejects_oversized_profile_before_writing`: asserts `ValueError` and `not out_dir.exists()` when target profile budget is too small.
  - `test_export_graph_package_casts_precision_and_preserves_tied_weights`: re-targets `fp32` tied package to `bf16`, verifying saved safetensors dtype is `torch.bfloat16` and `readouts.lm_head.weight` remains omitted cleanly.
  - `test_cli_export_end_to_end`: invokes `farabi export` on tiny package -> `profiles/80gb-h100.yaml`, checking JSON output and saved files.
- [ ] **Step 2: Run tests to verify failure**
  - Run: `uv run pytest tests/adapters/test_export.py -v`
  - Expected: FAIL.
- [ ] **Step 3: Implement `src/farabi/adapters/export.py`, export from `adapters/__init__.py`, wire `farabi export` and `farabi agent run` in `src/farabi/cli.py`**
- [ ] **Step 4: Run tests**
  - Run: `uv run pytest tests/adapters/test_export.py tests/core/test_isolation.py tests/test_cli_graph.py -q`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git commit -m "feat(adapters,cli): add portable farabi export with profile retargeting and farabi agent run"`

---

### Task 6: Phase 4 Proof Run (`farabi export` Re-Targeting + Bounded `ml_workflow` Eval on `Qwen/Qwen2.5-0.5B-Instruct`)

**Files:**
- Create: `experiments/phase4-ml-workflow-qwen25-05b/card.yaml`
- Create: `docs/experiments/2026-12-23-phase4-export-and-ml-workflow.md`

- [ ] **Step 1: Pre-register `experiments/phase4-ml-workflow-qwen25-05b/card.yaml`** (`track: explore`, `rung: probe`, explicit `hypothesis`, `metric`, `win_margin` before spending GPU time!).
- [ ] **Step 2: Verify `farabi export` re-targeting on `reports/phase3-qwen25-05b-bf16` (zero download)**
  - Re-target to `profiles/16gb-consumer.yaml`, `profiles/80gb-h100.yaml`, and `cpu` (`reports/phase4-export-*`, gitignored); verify `load_graph_package` loads and `farabi graph validate` succeeds on every target profile.
- [ ] **Step 3: Run bounded `ml_workflow` smoke eval (`--suites ml_workflow --limit 4`, `--local-files-only`) on `Qwen/Qwen2.5-0.5B-Instruct` via `ml_bwrap`**
  - Record exact `screen/ml_workflow` score, `sandbox_profile: "ml_bwrap"`, `peak_vram_mib`, `tokens_per_s`, `wall_seconds`, `monotonic_seconds`, `kernel_backends`, and transcript summary.
- [ ] **Step 4: Run full host suite (`uv run pytest -m "not gpu" -q`) + targeted GPU suite**
- [ ] **Step 5: Write `docs/experiments/2026-12-23-phase4-export-and-ml-workflow.md`, update card, and commit**
  - `git commit -m "exp(phase4): record portable export retargeting and bounded ml_workflow smoke eval"`

---

## Self-Review Check

- **Spec coverage:** Covers all Phase 4 deliverables from Spec §6 (`ml_workflow` suite on separate `ml_bwrap` sandbox profile leaving stdlib `sandbox` untouched, minimal graph-agnostic `farabi.agent` loop emitting schema-v1 JSONL events, `farabi export` portable package + hardware re-targeting), plus all Phase 3 parked hardening minors (Task 1). Phase 5 (frontend UI) remains explicitly deferred to a separate spec per Spec §2.
- **Type consistency:** `ML_SANDBOX_PROFILE`, `MLSandbox`, `ML_FAMILIES`, `generate_ml_tasks`, `AgentConfig`, `AgentRunResult`, `run_agent`, `GraphGenerator`, `export_graph_package` match verbatim across tasks.
- **Isolation & safety:** Zero `transformers`/`bitsandbytes` in `core/plugins/profiles/train/bench/agent/adapters/{package,parity,export}.py`; stdlib `sandbox/tools.py` & `test_tools.py` untouched; `ml_bwrap` hides CUDA (`CUDA_VISIBLE_DEVICES=""`).
