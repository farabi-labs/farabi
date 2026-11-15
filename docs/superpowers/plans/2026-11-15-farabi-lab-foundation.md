# Farabi Lab Foundation and Scouting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the shared lab (environment, GPU queue, experiment cards, evaluation harness, micro-bench) and produce the scouted experiment slate that the owner approves before any model surgery starts.

**Architecture:** One Python package, `farabi`, with small single-purpose modules. Every GPU job passes through one file lock. Every experiment is a YAML card written before it runs; the leaderboard is generated from the cards. Models are reached only through one `Generator` interface, so the harness never knows whether it is scoring a donor, a modified donor, or a micro-bench model.

**Tech Stack:** Python 3.12 (pinned with `uv`), PyTorch with a CUDA build that supports the RTX 5070, Hugging Face `transformers` + `datasets`, `bitsandbytes` for the quantized precisions, `pyyaml`, `numpy`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-11-15-farabi-0-design.md`

**Scope:** This plan covers Phase 0 (Foundation), Phase 1 (Scout) and the Phase 2 slate, up to the owner checkpoint. Phases 3 to 6 are planned after the slate is approved, because what they contain depends on what the scouts find.

## Global Constraints

- One GPU, 8,151 MiB VRAM. GPU work is strictly one job at a time; every GPU job runs inside `gpu_slot`.
- No single GPU job over 6 hours without the owner's approval.
- No single download over 30 GB without the owner's approval.
- Farabi-0 inference budget: peak VRAM at most 7.5 GB with at least 8k tokens of context.
- Training data: only openly licensed datasets, or data generated locally by open-weight models. No text written by Claude agents goes into training data.
- A held-out split is never used for training or for picking between variants.
- Evaluation sizes: tool-calling at least 1,000 held-out items; sandbox at least 200 tasks, 3 seeds each; reasoning at least 500 items.
- "Beats" means the paired-bootstrap 95% interval on the difference excludes zero. "Not materially worse" on reasoning means a drop of no more than 2 points.
- Licences: donor and datasets Apache-2.0 or MIT preferred; every downloaded asset's licence is read from its own card and recorded.
- No publishing to GitHub or Hugging Face in this plan.
- Each agent workflow stays under ten agents.
- Builder agents do not run `git commit`. The orchestrator commits after a task's tests pass, so parallel agents never race on the index.
- All dependencies are declared in Task 1. Later tasks do not edit `pyproject.toml`.

## Review Focus

1. **A GPU job dies while holding the lock.** The next job must acquire the slot, not wait forever. Test in Task 2.
2. **The model emits a malformed tool call** (broken JSON, unknown tool, missing argument). It is scored as wrong and the run continues. Test in Task 6 and Task 7.
3. **The held-out split is used by accident while comparing variants.** The eval CLI refuses held-out runs without `--final`, and every held-out run is logged. Test in Task 8.
4. **Model-written code in the sandbox loops forever or reaches outside its directory.** It is stopped by a timeout and confined to its temp directory. Test in Task 7.
5. **A model fails to load (out of memory).** The run ends with a card result of `status: failed` and the reason, not a missing record. Test in Task 8.

## File Structure

```
pyproject.toml                 dependencies, `farabi` console script
README.md                      what the project is, how to run the lab
src/farabi/
  gpu/queue.py                 the single GPU slot (file lock)
  gpu/meter.py                 peak VRAM and tokens-per-second measurement
  cards/schema.py              ExperimentCard: load, validate, save
  cards/leaderboard.py         LEADERBOARD.md generated from cards
  eval/stats.py                paired bootstrap, verdicts
  eval/types.py                Generator protocol, GenResult, ToolCall
  eval/toolcall.py             tool-calling suite: load items, score calls
  eval/sandbox/tools.py        calculator, files, python, doc search
  eval/sandbox/tasks.py        seeded task generators with checkers
  eval/sandbox/loop.py         the agent loop that drives a Generator
  eval/reasoning.py            reasoning suite
  eval/run.py                  `farabi eval` entry point
  models/fake.py               scripted Generator for tests
  models/hf.py                 Hugging Face Generator (quantized loading)
  micro/blocks.py              block registry + plain transformer baseline
  micro/train.py               equal-budget trainer for micro models
  cli.py                       argument parsing, subcommand dispatch
tests/                         mirrors src/farabi/
experiments/<id>/card.yaml     one directory per experiment
docs/scout/<topic>.md          scout reports
docs/slate.md                  the proposed donor and experiment slate
LEADERBOARD.md                 generated, never hand-edited
```

---

### Task 1: Repository, environment, GPU smoke test

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `README.md`, `src/farabi/__init__.py`, `src/farabi/cli.py`, `tests/test_env.py`

**Interfaces:**
- Produces: an installed `farabi` package; console script `farabi`; pytest marker `gpu` (tests that need the GPU; deselected by `-m "not gpu"`).

- [ ] **Step 1:** `git init`; `.gitignore` covers `.venv/`, `__pycache__/`, `*.pt`, `*.safetensors`, `*.gguf`, `data/`, `checkpoints/`, `.farabi/`.
- [ ] **Step 2:** `uv init --package --python 3.12`; declare dependencies: `torch`, `transformers`, `datasets`, `accelerate`, `bitsandbytes`, `pyyaml`, `numpy`; dev: `pytest`. Install `torch` from the PyTorch CUDA wheel index. Read the current PyTorch install page to pick the CUDA build that supports RTX 50-series cards; do not pick from memory.
- [ ] **Step 3: Write the tests**

```python
import pytest, torch

def test_python_version():
    import sys
    assert sys.version_info[:2] == (3, 12)

@pytest.mark.gpu
def test_cuda_matmul_runs_on_the_5070():
    assert torch.cuda.is_available()
    assert "5070" in torch.cuda.get_device_name(0)
    x = torch.randn(1024, 1024, device="cuda")
    assert torch.isfinite((x @ x).sum()).item()
```

- [ ] **Step 4:** Run `uv run pytest tests/test_env.py -v`. Expected: 2 passed. If the matmul fails with an unsupported-architecture error, the CUDA build is wrong: fix the wheel index and re-run.
- [ ] **Step 5:** `README.md`: one paragraph on the project, the two tracks, and `uv sync` / `uv run pytest`.
- [ ] **Step 6:** Commit: `chore: project skeleton and pinned environment`.

### Task 2: GPU queue and meter

**Files:**
- Create: `src/farabi/gpu/queue.py`, `src/farabi/gpu/meter.py`
- Test: `tests/gpu/test_queue.py`, `tests/gpu/test_meter.py`

**Interfaces:**
- Produces:
  - `gpu_slot(job: str, timeout_s: float | None = None, lock_path: Path = DEFAULT_LOCK) -> ContextManager[None]`. Blocks until the slot is free. Raises `GpuSlotTimeout` after `timeout_s`. `DEFAULT_LOCK = Path.home() / ".farabi" / "gpu.lock"`. While held, the lock file contains `{"job", "pid", "started"}` as JSON.
  - `current_holder(lock_path=DEFAULT_LOCK) -> dict | None`
  - `class VramMeter` context manager with `.peak_mib: float` after exit (from `torch.cuda.max_memory_allocated`, reset on entry).
  - `tokens_per_second(n_tokens: int, seconds: float) -> float`

- [ ] **Step 1: Write the failing tests**

```python
def test_second_job_waits_for_first(tmp_path):
    # process A holds the slot for 1.0 s; process B started 0.1 s later
    # must enter only after A exits: B_enter_time >= A_exit_time

def test_timeout_raises(tmp_path):
    # A holds; B with timeout_s=0.2 raises GpuSlotTimeout

def test_slot_is_released_when_holder_is_killed(tmp_path):
    # A acquires then is sent SIGKILL; B acquires within 1 s

def test_current_holder_reports_job_name(tmp_path):
    # inside gpu_slot("probe-7"): current_holder()["job"] == "probe-7"
    # after exit: current_holder() is None

def test_tokens_per_second():
    assert tokens_per_second(100, 4.0) == 25.0

def test_tokens_per_second_zero_time_is_zero():
    assert tokens_per_second(100, 0.0) == 0.0
```

- [ ] **Step 2:** Run `uv run pytest tests/gpu -v`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement with `fcntl.flock` on the lock file. The kernel drops an `flock` when its process dies, which is what makes the killed-holder test pass; do not use a PID file with manual cleanup. Also create `tests/conftest.py` with an autouse fixture that wraps every test marked `gpu` in `gpu_slot("pytest:<test name>")`, so GPU tests from parallel agents queue instead of colliding.
- [ ] **Step 4:** Run `uv run pytest tests/gpu -v`. Expected: 6 passed.
- [ ] **Step 5:** Commit: `feat: single-slot GPU queue and VRAM meter`.

### Task 3: Experiment cards and leaderboard

**Files:**
- Create: `src/farabi/cards/schema.py`, `src/farabi/cards/leaderboard.py`
- Test: `tests/cards/test_schema.py`, `tests/cards/test_leaderboard.py`

**Interfaces:**
- Produces:
  - `@dataclass ExperimentCard` with fields: `id: str`, `track: Literal["farabi-0","explore"]`, `axis: Literal["A","B","C","D","baseline"]`, `rung: Literal["probe","block-local","adapter","micro","measure"]`, `hypothesis: str`, `change: str`, `metric: str`, `win_margin: str`, `gpu_budget_hours: float`, `baseline_id: str | None`, `result: Result | None`.
  - `@dataclass Result`: `status: Literal["win","tie","loss","failed"]`, `scores: dict[str, float]`, `peak_vram_mib: float | None`, `tokens_per_s: float | None`, `gpu_hours: float`, `notes: str`, `verified_by: str | None`.
  - `load_card(path: Path) -> ExperimentCard`, `save_card(card, path) -> None`, `validate(card) -> list[str]` (empty list means valid).
  - `record_result(path: Path, result: Result) -> None`. Raises `CardNotPreRegistered` if any of `hypothesis`, `metric`, `win_margin` is empty.
  - `build_leaderboard(experiments_dir: Path) -> str` (markdown).

- [ ] **Step 1: Write the failing tests**

```python
def test_round_trip(tmp_path):            # save then load gives an equal card
def test_validate_rejects_budget_over_six_hours():
    # gpu_budget_hours=6.5 -> validate() contains "exceeds 6 h; needs owner approval"
def test_result_refused_without_pre_registration(tmp_path):
    # card with win_margin="" -> record_result raises CardNotPreRegistered
def test_leaderboard_groups_by_track_and_sorts_by_status(tmp_path):
    # three cards (win, loss, failed) -> rows ordered win, tie, loss, failed
def test_leaderboard_marks_unverified_wins(tmp_path):
    # status="win", verified_by=None -> row contains "unverified"
def test_leaderboard_with_no_cards_says_so(tmp_path):
    assert "No experiments yet" in build_leaderboard(tmp_path)
```

- [ ] **Step 2:** Run `uv run pytest tests/cards -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. YAML via `pyyaml`; unknown keys in a card file are a validation error, not silently dropped.
- [ ] **Step 4:** Run `uv run pytest tests/cards -v`. Expected: 6 passed.
- [ ] **Step 5:** Commit: `feat: pre-registered experiment cards and generated leaderboard`.

### Task 4: Statistics

**Files:**
- Create: `src/farabi/eval/stats.py`
- Test: `tests/eval/test_stats.py`

**Interfaces:**
- Produces:
  - `paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 10_000, seed: int = 0) -> BootResult` where `BootResult(mean_diff: float, lo: float, hi: float)` is `b - a` with a 95% interval.
  - `verdict(r: BootResult) -> Literal["win","tie","loss"]`: `win` if `lo > 0`, `loss` if `hi < 0`, else `tie`.
  - `reasoning_guard(donor_pct: float, model_pct: float) -> bool`: `True` when `donor_pct - model_pct <= 2.0`.

- [ ] **Step 1: Write the failing tests**

```python
def test_identical_scores_are_a_tie():
    r = paired_bootstrap([1,0,1,1]*50, [1,0,1,1]*50)
    assert r.mean_diff == 0 and verdict(r) == "tie"
def test_clear_gain_is_a_win():
    a = [0]*600 + [1]*400; b = [0]*400 + [1]*600      # +20 points, n=1000
    assert verdict(paired_bootstrap(a, b)) == "win"
def test_small_gain_on_small_sample_is_a_tie():
    a = [0]*52 + [1]*48; b = [0]*49 + [1]*51          # +3 points, n=100
    assert verdict(paired_bootstrap(a, b)) == "tie"
def test_same_seed_same_interval():
def test_length_mismatch_raises_value_error():
def test_empty_input_raises_value_error():
def test_reasoning_guard_boundary():
    assert reasoning_guard(60.0, 58.0) is True
    assert reasoning_guard(60.0, 57.9) is False
```

- [ ] **Step 2:** Run `uv run pytest tests/eval/test_stats.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement with `numpy`: resample item indices with replacement, the same indices for both arms (that is what makes it paired).
- [ ] **Step 4:** Run. Expected: 7 passed.
- [ ] **Step 5:** Commit: `feat: paired bootstrap and win/tie/loss verdicts`.

### Task 5: Generator interface, fake and Hugging Face generators

**Files:**
- Create: `src/farabi/eval/types.py`, `src/farabi/models/fake.py`, `src/farabi/models/hf.py`
- Test: `tests/models/test_fake.py`, `tests/models/test_hf.py`

**Interfaces:**
- Consumes: `gpu_slot`, `VramMeter` (Task 2).
- Produces:
  - `@dataclass ToolCall(name: str, arguments: dict)`
  - `@dataclass GenResult(text: str, tool_calls: list[ToolCall], malformed: bool, n_tokens: int, seconds: float)`
  - `class Generator(Protocol)`: `generate(self, messages: list[dict], tools: list[dict] | None, max_new_tokens: int, seed: int) -> GenResult`; attribute `name: str`.
  - `FakeGenerator(script: list[str])`: returns scripted raw outputs in order, parsed by the same parser as real models.
  - `parse_tool_calls(raw: str) -> tuple[list[ToolCall], bool]`: second value is `malformed`.
  - `HFGenerator(model_id: str, precision: Literal["bf16","8bit","4bit"])`: `precision` is required and has no default, because how weights are held on the GPU is an architectural choice under study, not a setting. `"bf16"` loads raw weights; the other two load through `bitsandbytes`. `name` includes the precision (for example `model-id@bf16`). Earlier drafts called this parameter `quant`. Uses the tokenizer's own chat template with `tools=`.
  - `class ModelLoadError(Exception)`: raised by `HFGenerator` on out-of-memory or missing weights, carrying the reason.

- [ ] **Step 1: Write the failing tests**

```python
def test_parse_one_valid_call():
    calls, bad = parse_tool_calls('<tool_call>{"name":"add","arguments":{"a":1,"b":2}}</tool_call>')
    assert calls == [ToolCall("add", {"a": 1, "b": 2})] and bad is False
def test_parse_broken_json_is_malformed_not_an_exception():
    calls, bad = parse_tool_calls('<tool_call>{"name":"add","arguments":{"a":1,</tool_call>')
    assert calls == [] and bad is True
def test_parse_plain_text_has_no_calls_and_is_not_malformed():
def test_parse_arguments_not_a_dict_is_malformed():
def test_fake_generator_replays_script_in_order():
def test_fake_generator_exhausted_raises_index_error():

@pytest.mark.gpu
def test_hf_generator_generates_and_reports_tokens():
    g = HFGenerator(SMOKE_MODEL, precision="bf16")
    r = g.generate([{"role":"user","content":"Say hi."}], None, 8, seed=0)
    assert 0 < r.n_tokens <= 8 and r.seconds > 0
@pytest.mark.gpu
def test_hf_generator_missing_model_raises_model_load_error():
```

- [ ] **Step 2:** Run `uv run pytest tests/models -v -m "not gpu"`. Expected: FAIL.
- [ ] **Step 3:** Implement. `SMOKE_MODEL` is a permissively licensed instruct model under 500M parameters; first choice `HuggingFaceTB/SmolLM2-135M-Instruct`. Read its model card to confirm the licence and that its chat template accepts tools before using it; record both in `README.md`. The tool-call tag format differs between model families, so `parse_tool_calls` takes the open/close tags from the tokenizer's template where it can and falls back to `<tool_call>`.
- [ ] **Step 4:** Run `uv run pytest tests/models -v`. Expected: 8 passed.
- [ ] **Step 5:** Commit: `feat: Generator interface with fake and Hugging Face backends`.

### Task 6: Tool-calling suite

**Files:**
- Create: `src/farabi/eval/toolcall.py`
- Test: `tests/eval/test_toolcall.py`, `tests/eval/fixtures/toolcall_tiny.jsonl`

**Interfaces:**
- Consumes: `Generator`, `ToolCall`, `GenResult` (Task 5).
- Produces:
  - Item format, one JSON object per line: `{"id", "messages", "tools", "gold": [{"name", "arguments"}], "split": "dev"|"heldout"}`.
  - `load_items(path: Path, split: str) -> list[dict]`
  - `score_call(pred: list[ToolCall], gold: list[dict]) -> float`: 1.0 only if the same tool names in the same order with equal arguments after normalization (numeric strings equal numbers, string whitespace stripped, key order ignored); otherwise 0.0.
  - `run_toolcall(gen: Generator, items: list[dict], seed: int) -> list[float]` (one score per item, in item order).

- [ ] **Step 1: Write the failing tests**

```python
def test_exact_match_scores_one():
def test_wrong_tool_name_scores_zero():
def test_numeric_string_equals_number():
    assert score_call([ToolCall("add", {"a": "1"})], [{"name":"add","arguments":{"a":1}}]) == 1.0
def test_extra_call_scores_zero():
def test_no_call_when_gold_expects_none_scores_one():
def test_malformed_output_scores_zero_and_run_continues():
    gen = FakeGenerator(['<tool_call>{bad', GOOD_CALL])
    assert run_toolcall(gen, two_items, seed=0) == [0.0, 1.0]
def test_load_items_filters_by_split():
def test_load_items_rejects_item_without_split():   # raises ValueError naming the id
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. The real dataset is chosen by the evals scout (Task 10) and converted to this item format in the slate task; this task ships only the format, the scorer and the fixture.
- [ ] **Step 4:** Run `uv run pytest tests/eval/test_toolcall.py -v`. Expected: 8 passed.
- [ ] **Step 5:** Commit: `feat: tool-calling suite and scorer`.

### Task 7: Sandbox for multi-step tasks

**Files:**
- Create: `src/farabi/eval/sandbox/tools.py`, `src/farabi/eval/sandbox/tasks.py`, `src/farabi/eval/sandbox/loop.py`
- Test: `tests/eval/sandbox/test_tools.py`, `test_tasks.py`, `test_loop.py`

**Interfaces:**
- Consumes: `Generator`, `ToolCall` (Task 5).
- Produces:
  - `class Sandbox(root: Path)` with tools `calculator(expression)`, `read_file(path)`, `write_file(path, content)`, `list_files()`, `run_python(code)`, `search_docs(query)`; `Sandbox.schemas() -> list[dict]`; `Sandbox.call(call: ToolCall) -> str` (errors come back as strings starting `ERROR:`; it never raises on bad model input).
  - `@dataclass Task(id: str, prompt: str, setup: Callable[[Sandbox], None], check: Callable[[Sandbox, str], bool], min_steps: int)`
  - `generate_tasks(seed: int, n: int) -> list[Task]`: deterministic. Seeds 0 to 999 are `dev`; seeds 1000 and above are `heldout`.
  - `run_task(gen: Generator, task: Task, seed: int, max_steps: int = 12) -> TaskRun` where `TaskRun(success: bool, steps: int, malformed_calls: int, seconds: float)`.
  - Limits: `run_python` timeout 5 s, memory cap 512 MB, working directory the sandbox root; tool output truncated to 4,000 characters.

- [ ] **Step 1: Write the failing tests**

```python
def test_calculator_evaluates_arithmetic():        # "2*(3+4)" -> "14"
def test_calculator_refuses_names_and_calls():     # "__import__('os')" -> startswith "ERROR:"
def test_write_then_read_round_trip(tmp_path):
def test_path_escape_is_refused(tmp_path):
    assert Sandbox(tmp_path).call(ToolCall("read_file", {"path": "../../etc/passwd"})).startswith("ERROR:")
def test_absolute_path_is_refused(tmp_path):
def test_run_python_infinite_loop_times_out(tmp_path):
    out = Sandbox(tmp_path).call(ToolCall("run_python", {"code": "while True: pass"}))
    assert out.startswith("ERROR: timeout")
def test_unknown_tool_returns_error_string(tmp_path):
def test_missing_argument_returns_error_string(tmp_path):
def test_generate_tasks_is_deterministic():
    assert [t.id for t in generate_tasks(7, 5)] == [t.id for t in generate_tasks(7, 5)]
def test_every_generated_task_needs_at_least_two_steps():
    assert all(t.min_steps >= 2 for t in generate_tasks(0, 50))
def test_scripted_correct_agent_succeeds(tmp_path):   # FakeGenerator plays the right calls -> success True
def test_agent_that_never_stops_hits_max_steps(tmp_path):   # success False, steps == 12
def test_malformed_call_is_counted_and_loop_continues(tmp_path):
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Task families (at least five, so 200 tasks are not one template): file bookkeeping (read several files, write a computed summary), multi-hop document lookup, compute-then-store with the calculator, write-and-run a short program whose output is checked, find-and-fix a value across files. `check` inspects the sandbox state and the final answer; it never inspects the transcript. `run_python` uses a subprocess with `resource` limits; `calculator` parses with `ast` and allows only numeric literals and arithmetic operators.
- [ ] **Step 4:** Run `uv run pytest tests/eval/sandbox -v`. Expected: 13 passed.
- [ ] **Step 5:** Commit: `feat: sandboxed multi-step task suite`.

### Task 8: Reasoning suite, eval entry point, end-to-end smoke

**Files:**
- Create: `src/farabi/eval/reasoning.py`, `src/farabi/eval/run.py`; Modify: `src/farabi/cli.py`
- Test: `tests/eval/test_reasoning.py`, `tests/eval/test_run.py`

**Interfaces:**
- Consumes: everything from Tasks 2 to 7.
- Produces:
  - Reasoning item format: `{"id", "question", "answer", "split"}`; `score_answer(text: str, gold: str) -> float` (extracts the last number or the last option letter in `text`).
  - `run_eval(gen_factory: Callable[[], Generator], suites: list[str], split: str, final: bool, card_path: Path | None, data_dir: Path) -> EvalReport` with `EvalReport(scores: dict[str, list[float]], means: dict[str, float], peak_vram_mib, tokens_per_s, gpu_hours, status)`.
  - CLI: `farabi eval --model <hf-id> --precision <bf16|8bit|4bit> --suites toolcall,sandbox,reasoning --split dev [--final] [--card experiments/<id>/card.yaml]`.
  - `--precision` is required; there is no default. `farabi leaderboard` writes `LEADERBOARD.md`.
  - Rule: `split == "heldout"` without `final=True` raises `HeldOutRefused`. Every held-out run appends a line to `experiments/heldout_log.jsonl` (time, model name, card id).
  - Rule: `ModelLoadError` from the factory yields `EvalReport(status="failed")` and, when a card is given, a `Result(status="failed", notes=<reason>)` on it.

- [ ] **Step 1: Write the failing tests**

```python
def test_score_answer_takes_last_number():
    assert score_answer("First 12, so the answer is 42.", "42") == 1.0
def test_score_answer_option_letter():
def test_score_answer_no_answer_is_zero():
def test_heldout_without_final_is_refused(tmp_path):      # raises HeldOutRefused
def test_heldout_with_final_is_logged(tmp_path):          # one line added to heldout_log.jsonl
def test_load_failure_writes_failed_result_to_card(tmp_path):
    # factory raises ModelLoadError("CUDA out of memory") -> card.result.status == "failed"
    # and "out of memory" in card.result.notes
def test_run_eval_with_fake_generator_reports_all_suites(tmp_path):
def test_run_eval_takes_the_gpu_slot(tmp_path):           # current_holder() is set during the run

@pytest.mark.gpu
def test_end_to_end_smoke_on_smoke_model(tmp_path):
    # farabi eval --model SMOKE_MODEL --precision bf16 --suites toolcall,sandbox,reasoning --split dev
    # on the tiny fixtures: exits 0, report has three suites, peak_vram_mib > 0, tokens_per_s > 0
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. The whole run happens inside one `gpu_slot` and one `VramMeter`.
- [ ] **Step 4:** Run `uv run pytest -v`. Expected: every test in the repository passes.
- [ ] **Step 5:** Run the smoke model on the fixtures from the command line and paste the report into `README.md` as the worked example.
- [ ] **Step 6:** Commit: `feat: eval entry point with held-out guard and failure records`.

### Task 9: Micro-bench (Track 2 instrument)

**Files:**
- Create: `src/farabi/micro/blocks.py`, `src/farabi/micro/train.py`; Modify: `src/farabi/cli.py`
- Test: `tests/micro/test_blocks.py`, `tests/micro/test_train.py`

**Interfaces:**
- Consumes: `gpu_slot`, `VramMeter`, `ExperimentCard`, `record_result`.
- Produces:
  - `register_block(name: str)` decorator; `BLOCKS: dict[str, type[nn.Module]]`. A block is `nn.Module` with `__init__(self, d_model: int, n_heads: int)` and `forward(self, x: Tensor, mask: Tensor) -> Tensor`.
  - `"baseline"` block: pre-norm transformer block (causal self-attention + MLP), registered by default.
  - `MicroLM(vocab: int, d_model: int, n_layers: int, n_heads: int, block: str, loops: int = 1)`. `loops > 1` applies the layer stack that many times with shared weights, so Axis B is testable from day one.
  - `count_params(model) -> int`
  - `train_micro(cfg: MicroConfig, card_path: Path | None) -> MicroResult` with `MicroConfig(block, d_model, n_layers, n_heads, loops, seq_len, batch_size, max_steps, max_minutes, seed, data_path)` and `MicroResult(val_loss, params, steps, minutes, peak_vram_mib)`.
  - Stopping rule: whichever of `max_steps` or `max_minutes` comes first, so two blocks can be compared at equal wall-clock or at equal steps.
  - CLI: `farabi micro --block baseline --d-model 256 --layers 6 --heads 8 --minutes 20 --data <path>`.

- [ ] **Step 1: Write the failing tests**

```python
def test_baseline_block_is_registered():
def test_unknown_block_raises_key_error_naming_available_blocks():
def test_forward_shape():                      # (2, 16) tokens -> (2, 16, vocab) logits
def test_causal_mask_blocks_the_future():
    # changing token t+1 does not change logits at position t
def test_loops_do_not_add_parameters():
    assert count_params(MicroLM(..., loops=1)) == count_params(MicroLM(..., loops=3))
def test_same_seed_same_first_loss():
def test_loss_falls_on_a_repeating_pattern():   # CPU, 200 steps, final loss < 0.5 * first loss
def test_max_minutes_stops_training():          # max_minutes tiny -> steps < max_steps
```

- [ ] **Step 2:** Run `uv run pytest tests/micro -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. The training corpus is chosen in the slate task (an openly licensed text set small enough for sub-hour runs); tests use a synthetic repeating pattern and need no download.
- [ ] **Step 4:** Run. Expected: 8 passed.
- [ ] **Step 5:** Commit: `feat: micro-bench with block registry and weight-shared looping`.

### Task 10: Scouts (six agents in parallel, no GPU, no code)

**Files:**
- Create: `docs/scout/axis-a-attention.md`, `axis-b-looping.md`, `axis-c-readout.md`, `axis-d-sparse-activation.md`, `donor.md`, `evals-and-data.md`

**Interfaces:**
- Produces: six reports in one fixed shape, so the slate task can merge them.

Each scout searches current sources (papers, model cards, repositories); the field moves monthly and recall is not a source. Each report contains:

1. **Ranked proposals** (five to eight). For each: name; one-sentence hypothesis; rung (`probe`, `block-local`, `adapter`, `micro`, `measure`); the metric it should move; estimated GPU-hours; why it fits in 8 GB; what result would kill it.
2. **Sources.** For each claim a proposal rests on: the URL and the quoted sentence that supports it. A claim with no quotable sentence is marked `unverified`.
3. **What has already been tried and failed**, with sources. This matters as much as what worked.
4. **The scout's own top pick and its weakest point.**

Briefs:

- [ ] **Axis A, attention operators:** alternatives and modifications to softmax attention that could be swapped into an existing block and trained block-locally; context length per GB of VRAM; key-value cache cost.
- [ ] **Axis B, looping:** weight-shared recurrence, repeating layer ranges of a frozen model, adaptive depth and halting, early exit. Which layer ranges tolerate repetition, and what training makes looping stable.
- [ ] **Axis C, probability readout:** decoding that uses more than the final distribution (contrasting layers, entropy or confidence signals, grammar-constrained output for tool calls, sampling-and-voting). Which signals could gate Axis B's loop count.
- [ ] **Axis D, sparse activation:** how sparse activations in current small models already are; predicting which neurons or layers a token needs; loading only part of a model into VRAM and paging the rest from system RAM or disk; mixture-of-experts with experts held off-GPU. Include measured costs of moving weights between disk, RAM and VRAM.
- [ ] **Donor:** open-weight models of 1.5B to 4B parameters available now. For each candidate: licence (quoted from its card), native tool-calling support, block structure, measured or reported 4-bit VRAM use at 8k context, known tool-calling scores. Recommend one and a runner-up.
- [ ] **Evals and data:** an openly licensed function-calling set with at least 1,000 items to hold out; a reasoning benchmark with at least 500 items; openly licensed tool-use training data for the adapter rung; a small open text corpus for the micro-bench. Quote every licence. Flag any overlap between candidate training data and candidate evaluation data.

- [ ] **Final step:** the orchestrator reads all six, opens three sources per report at random to check that the quoted sentence is there, and commits: `docs: scout reports`.

### Task 11: The slate (orchestrator, then owner checkpoint)

**Files:**
- Create: `docs/slate.md`, `experiments/<id>/card.yaml` for each slated experiment, `data/` conversions of the chosen evaluation sets
- Modify: `README.md`

**Interfaces:**
- Consumes: the six scout reports; `farabi eval`; `ExperimentCard`.
- Produces: the approved input to the Phase 3 plan.

- [ ] **Step 1:** Convert the chosen function-calling and reasoning sets to the item formats from Tasks 6 and 8, with `dev` and `heldout` splits fixed by item-id hash. Confirm the counts meet the Global Constraints (1,000 / 500 held out).
- [ ] **Step 2:** Download the recommended donor (check its size against the 30 GB rule first). Run `farabi eval --split dev` on it at every precision that fits: `bf16`, `8bit`, `4bit`. Record one baseline card per precision (`baseline-d-bf16`, and so on). Which precision Farabi-0 uses is decided by experiment, not assumed.
- [ ] **Step 3:** Measure the donor's peak VRAM and tokens per second at 8k context. If peak VRAM exceeds 7.5 GB, switch to the runner-up and repeat Step 2.
- [ ] **Step 4:** Write `docs/slate.md`: the donor and why; the baseline numbers; the slated experiments in run order, cheapest falsification first, each with its card; the total GPU-hours against the monthly budget (60% Track 1, 40% Track 2); what was left out and why.
- [ ] **Step 5:** Run `validate()` on every card. Expected: no errors.
- [ ] **Step 6:** Run `farabi leaderboard`. Expected: `LEADERBOARD.md` shows the baseline and the slated experiments as pending.
- [ ] **Step 7:** Commit: `docs: experiment slate and donor baseline`.
- [ ] **Step 8: Owner checkpoint (blocking).** Present the slate. Phases 3 to 5 do not start until the owner says yes.

## Execution order

```
Task 1 ──┬── Task 2 ──┐
         ├── Task 3 ──┤
         ├── Task 4 ──┼── Task 5 ── Task 6 ──┐
         │            │            Task 7 ──┼── Task 8 ──┐
         │            └── Task 9 ───────────┘            ├── Task 11 ── owner
         └── Task 10 (six scouts, runs alongside 2 to 9) ─┘
```

Two agent workflows, each under ten agents: the scouts (six), and the builders (Tasks 2 to 9, with a separate reviewer per task). GPU tests from different tasks cannot collide, because each one takes `gpu_slot`.
