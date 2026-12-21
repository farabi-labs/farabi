# Farabi Phase 0 & 1 — Integrity Reset & Modular Core Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Repair every DEFCON 1 evaluation-integrity flaw (Phase 0) and build the non-Transformer-first, dual-mode `farabi.core` engine with `HardwareProfile` validation, JSONL event streaming, and a standard Transformer baseline plugin set wired into `farabi micro` (Phase 1).

**Architecture:** Phase 0 lands clean parser/scorer provenance, leak-free `toolcall.jsonl` splitting, total-VRAM metering, and per-item JSONL transcripts on the existing harness without changing `bwrap` sandbox rules. Phase 1 introduces a pure-PyTorch `src/farabi/core/` package (zero imports from `transformers` or `bitsandbytes`) with dual-mode `forward(x, state, ctx)` contracts, a declarative YAML/JSON `GraphSpec`, a fail-loud `(precision, placement, mode)` + memory validator against `HardwareProfile` YAML files, and the baseline Transformer plugins verified for full-sequence vs. incremental-decode parity.

**Tech Stack:** Python 3.12 (`uv`), PyTorch 2.15.0+cu134, PyYAML, NumPy, pytest. `transformers` and `bitsandbytes` remain outside `src/farabi/core/`.

**Spec:** [2026-12-21-farabi-modular-core-design.md](../specs/2026-12-21-farabi-modular-core-design.md)

**Scope note:** This is Plan 1 of 4 for the approved spec. Follow-on plans cover:
- Plan 2: Post-Transformer core plugins (`causal_conv`, `gated_deltanet`, `sparse_topk`, `moe_routed`, `damped_loop`, `adaptive_halt`, `slot_working_memory`, `halt_uncertainty_head`) and equal-budget scratch comparisons on `8gb-laptop`.
- Plan 3: Donor transplant adapter (`LlamaForCausalLM`), logit-parity gate, and offline activation-cached block-local distillation.
- Plan 4: `ml_workflow` suite on separate `ml_bwrap` sandbox profile, minimal graph-agnostic local agent loop, and `farabi export`.

---

## Global Constraints

- `src/farabi/core/` MUST NOT import `transformers` or `bitsandbytes` (enforced by automated import test).
- `src/farabi/eval/sandbox/tools.py` and `tests/eval/sandbox/test_tools.py` MUST remain untouched in this plan (stdlib-only `sandbox` profile preserved for existing suite).
- Precision has **no hidden default** in `GraphSpec` or CLI eval/run paths; every node explicitly names `precision` and `placement`.
- `8gb-laptop.yaml` enforces `vram_budget_mib: 7500` on **total process VRAM** (`reserved_peak_mib + idle_context_mib`), recording both `vram_total_mib: 8151` (`nvidia-smi`) and `torch_usable_mib: 8123` (`torch.cuda.get_device_properties(0).total_memory // 2**20`), `idle_context_mib: 550`, `ram_gb: 15.3`, `target_context: 8192`.
- Default XML parser mode is `strict-v1` (HEAD `8b91131` JSON-only behavior; **no** `ast.literal_eval`); Python-literal fallback exists only under explicit opt-in `xml-pylit-v1`.
- Dual-mode contract from day 1: `forward(x, state, ctx) -> tuple[Tensor, NodeState]` handles `state=None` (full-sequence parallel training with autograd) and cached incremental decode (`CoreState`).
- Live backend scope for Phase 1: `bf16`/`fp32` (scratch training & inference) + `cpu` placement validation; unimplemented `(precision, placement, mode)` tuples (`fp8`, `int8`, `nf4` training, `disk-paged`) MUST fail loudly during validation.
- Existing `experiments/baseline-minicpm5-2b-bf16/card.yaml` stays preserved as historical reference tagged `dirty_tree / unverified_transcripts`.
- All GPU tests run under `@pytest.mark.gpu` and serialize through `farabi.gpu.queue.gpu_slot`.

## Review Focus

1. **Unclosed/stray `<param>` or `<parameter>` tags inside a closed `<function>` block** — must set `malformed=True` instead of silently dropping the argument (pinned in Task 1).
2. **Existing `toolcall.jsonl` dev-to-heldout migration on re-split** — re-splitting must keep all 200 previously inspected `dev` items pinned in `dev` and have zero normalized first-user-message overlap across splits (pinned in Task 2).
3. **Laptop suspend / dirty git tree / missing kernel fallbacks during eval** — reports must record `wall_seconds`, `monotonic_seconds`, `git_sha`, `git_dirty`, `git_diff_hash`, `parser_version`, `kernel_backends`, and full JSONL transcripts even on partial suite data (pinned in Task 3).
4. **Full-sequence vs. cached incremental-decode drift with GQA/causal masking and `logits_to_keep`** — feeding tokens 0..T-1 in one call (`state=None`) vs. prefill + token-by-token step (`CoreState`) must produce identical logits within dtype tolerance, and `slice_batch()` / `detach()` / `memory_bytes()` must not leak references or crash on `None` node states (pinned in Tasks 7–8).
5. **Unimplemented `(precision, placement, mode)` or over-budget `8gb-laptop` graphs** — `validate_graph()` must reject `fp8`/`disk-paged`/mixed quantized autograd and any graph whose estimated `weights + state(target_context) + transient + idle_context_mib > vram_budget_mib` with a component breakdown *before* allocating CUDA memory (pinned in Task 6).

---

## File Structure

### Phase 0 — Integrity Reset
- Modify: `src/farabi/eval/formats.py` — restore `strict-v1` default (no `ast.literal_eval`), add explicit `parser_mode` (`"strict-v1"` | `"xml-pylit-v1"`), detect unclosed/malformed inner `<param>`/`<parameter>` tags.
- Modify: `tests/eval/test_formats.py` — test `strict-v1` vs. `xml-pylit-v1` and unclosed inner param tags.
- Modify: `src/farabi/eval/toolcall.py` — add configurable normalization mode (`"bfcl-loose"` | `"strict"`), compute `toolcall_exec` and `toolcall_abstention` sub-metrics alongside `toolcall_overall`.
- Modify: `src/farabi/eval/reasoning.py` — add `EXTRACTOR_VERSION` and optional final-answer marker parsing (`#### <ans>` / `final answer: <ans>`) before falling back to last number/letter.
- Modify: `scripts/prepare_eval_data.py` — group-hash split on normalized first user message, pin first 200 historical `dev` IDs to `dev`, drop `live_multiple_1052-79-0`.
- Create: `src/farabi/eval/provenance.py` — collect `git_sha`, `git_dirty`, `git_diff_hash`, `kernel_backends` (`causal_conv1d`, `fla`), `parser_version`, `extractor_version`, `wall_seconds`, `monotonic_seconds`, `idle_context_mib`.
- Modify: `src/farabi/gpu/meter.py` — capture `idle_context_mib` helper (`total_estimated_mib = peak_mib + idle_context_mib`).
- Modify: `src/farabi/eval/run.py` — persist JSONL transcripts, provenance block, `sub_metrics` (`toolcall_exec`, `toolcall_abstention`), `screen` label when `limit is not None`, both `wall_seconds` and `monotonic_seconds`.
- Modify: `src/farabi/models/hf.py` & `src/farabi/cli.py` — wire `--parser-mode` (default `strict-v1`) and `--norm-mode` (default `bfcl-loose`), pass parser metadata into provenance.
- Modify: `experiments/baseline-minicpm5-2b-bf16/card.yaml` — append historical tag note (`dirty_tree / unverified_transcripts`).
- Create/Update: `tests/eval/test_provenance.py`, `tests/eval/test_toolcall_split.py`, `tests/eval/test_toolcall.py`, `tests/eval/test_reasoning.py`, `tests/eval/test_run.py`, `tests/eval/test_run_records.py`, `tests/gpu/test_meter.py`.

### Phase 1 — `farabi.core` Foundation
- Create: `src/farabi/core/__init__.py`
- Create: `src/farabi/core/state.py` — `CoreState`, `ExecContext`, `NodeState`.
- Create: `src/farabi/core/contracts.py` — `PluginMeta`, `Encoder`, `SequenceMixer`, `ChannelMixer`, `DepthSchedule`, `MemoryModule`, `Readout`, `PrecisionSpec`, `PlacementSpec`.
- Create: `src/farabi/core/registry.py` — typed plugin registries with `.register()` and JSON-serializable `.describe()`.
- Create: `src/farabi/core/events.py` — `EventEmitter` writing typed, schema-versioned JSONL events.
- Create: `src/farabi/core/graph.py` — `GraphSpec`, `NodeSpec`, `ScheduleSpec`, YAML/JSON load/save, `ModularModel`, `count_params()` (distinct + active), dual-mode `forward(tokens, state, ctx)` and `generate_step()`.
- Create: `src/farabi/profiles/__init__.py`, `src/farabi/profiles/schema.py`, `src/farabi/profiles/estimate.py` — `HardwareProfile` loader, component VRAM estimator, fail-loud `validate_graph()`.
- Create: `profiles/8gb-laptop.yaml`, `profiles/16gb-consumer.yaml`, `profiles/24gb-workstation.yaml`, `profiles/48gb-gpu.yaml`, `profiles/80gb-h100.yaml`, `profiles/multi-gpu-template.yaml`.
- Create: `src/farabi/plugins/__init__.py`, `src/farabi/plugins/encoders/byte.py`, `src/farabi/plugins/mixers/softmax_attn.py`, `src/farabi/plugins/channels/mlp.py`, `src/farabi/plugins/depth/sequential.py`, `src/farabi/plugins/readouts/lm_head.py`.
- Create: `src/farabi/train/__init__.py`, `src/farabi/train/smoke.py`, `src/farabi/train/scratch.py` — 1-batch pre-flight smoke gate and `GraphSpec`-driven equal-budget scratch trainer emitting `events.py` JSONL events.
- Create: `configs/graphs/micro-transformer-baseline.yaml` — standard byte-level Transformer expressed as a `GraphSpec`.
- Modify: `src/farabi/micro/blocks.py` & `src/farabi/micro/train.py` — delegate baseline micro runs through `GraphSpec` + `ModularModel` + `farabi.train.scratch` while keeping existing `farabi micro` CLI flags working.
- Modify: `src/farabi/cli.py` — add `farabi graph validate --graph <yaml> --profile <yaml>`.
- Create tests: `tests/core/test_isolation.py`, `tests/core/test_state.py`, `tests/core/test_registry.py`, `tests/core/test_events.py`, `tests/core/test_graph_and_parity.py`, `tests/profiles/test_profiles.py`, `tests/plugins/test_transformer_baseline.py`, `tests/train/test_smoke_and_scratch.py`, `tests/test_cli_graph.py`.

---

## Phase 0 Tasks — Integrity Reset

### Task 1: Parser hardening (`strict-v1` vs `xml-pylit-v1` + unclosed inner params)

**Files:**
- Modify: `src/farabi/eval/formats.py`
- Modify: `tests/eval/test_formats.py`

**Interfaces:**
- Consumes: `farabi.eval.types.ToolCall`, `parse_tool_calls`.
- Produces:
  - `PARSER_MODES = ("strict-v1", "xml-pylit-v1")`
  - `parse_function_equals(raw: str, tools: list[dict] | None = None, *, mode: str = "strict-v1") -> tuple[list[ToolCall], bool]`
  - `parse_function_name(raw: str, tools: list[dict] | None = None, *, mode: str = "strict-v1") -> tuple[list[ToolCall], bool]`
  - `parse_json_tags(raw: str, tools: list[dict] | None = None, *, mode: str = "strict-v1") -> tuple[list[ToolCall], bool]`
  - `get_parser(fmt: str, mode: str = "strict-v1")` returning callable `(raw, tools) -> (calls, malformed)`.

- [ ] **Step 1: Write failing tests in `tests/eval/test_formats.py`**

Replace `test_python_literals_in_xml_values_are_read` with:
```python
def test_strict_v1_rejects_python_literal_eval():
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
        "flag": {"type": "boolean"}, "xs": {"type": "array"}, "d": {"type": "object"}, "s": {"type": "string"}}}}}]
    raw = ('<function name="f"><param name="flag">True</param><param name="xs">[\'a\', \'b\']</param>'
           '<param name="d">{\'k\': 1}</param><param name="s">True</param></function>')
    calls, bad = parse_function_name(raw, tools, mode="strict-v1")
    assert calls[0].arguments == {"flag": "True", "xs": "['a', 'b']", "d": "{'k': 1}", "s": "True"} and bad is False


def test_xml_pylit_v1_opt_in_reads_python_literals():
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
        "flag": {"type": "boolean"}, "xs": {"type": "array"}, "d": {"type": "object"}, "s": {"type": "string"}}}}}]
    raw = ('<function name="f"><param name="flag">True</param><param name="xs">[\'a\', \'b\']</param>'
           '<param name="d">{\'k\': 1}</param><param name="s">True</param></function>')
    calls, bad = parse_function_name(raw, tools, mode="xml-pylit-v1")
    assert calls[0].arguments == {"flag": True, "xs": ["a", "b"], "d": {"k": 1}, "s": "True"} and bad is False


def test_unclosed_inner_param_sets_malformed():
    raw_name = '<function name="f"><param name="flag">true</param><param name="name">unclosed</function>'
    calls, bad = parse_function_name(raw_name, None)
    assert bad is True and calls == []

    raw_eq = '<tool_call><function=f><parameter=a>1</parameter><parameter=b>unclosed</function></tool_call>'
    calls_eq, bad_eq = parse_function_equals(raw_eq, None)
    assert bad_eq is True and calls_eq == []


def test_unknown_parser_mode_raises():
    import pytest
    with pytest.raises(ValueError, match="parser mode"):
        parse_function_name('<function name="f"></function>', None, mode="loose")
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/eval/test_formats.py -v`
Expected: FAIL (`TypeError: unexpected keyword argument 'mode'` / `bad is False`).

- [ ] **Step 3: Implement `mode` and inner-param completeness check in `src/farabi/eval/formats.py`**

Key requirements:
- Validate `mode in PARSER_MODES`; raise `ValueError(f"unknown parser mode {mode!r}; expected {PARSER_MODES}")`.
- Only call `ast.literal_eval` when `mode == "xml-pylit-v1"`.
- After scanning `_EQ_PARAM` / `_NAME_PARAM` inside a function body, remove all matched spans (plus whitespace) and assert nothing remains — any leftover text (e.g., an unclosed `<param ...>` / `<parameter ...>` tag or stray markup) sets `malformed = True` and omits that call.
- Add `get_parser(fmt: str, mode: str = "strict-v1")` wrapping `PARSERS[fmt]` with `functools.partial`.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/eval/test_formats.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/farabi/eval/formats.py tests/eval/test_formats.py
git commit -m "fix(eval): restore strict-v1 XML parsing, add opt-in xml-pylit-v1, catch unclosed params"
```

---

### Task 2: Toolcall sub-metrics, normalization modes, reasoning extractor, and leak-free re-split

**Files:**
- Modify: `src/farabi/eval/toolcall.py`
- Modify: `src/farabi/eval/reasoning.py`
- Modify: `scripts/prepare_eval_data.py`
- Modify: `tests/eval/test_toolcall.py`
- Modify: `tests/eval/test_reasoning.py`
- Create: `tests/eval/test_toolcall_split.py`

**Interfaces:**
- Produces:
  - `NORM_MODES = ("bfcl-loose", "strict")`
  - `score_call(pred: list[ToolCall], gold: list[dict], alternatives: bool = False, *, norm_mode: str = "bfcl-loose") -> float`
  - `split_toolcall_submetrics(items: list[dict], scores: list[float]) -> dict[str, float]` returning `{"toolcall_overall": ..., "toolcall_exec": ..., "toolcall_abstention": ...}` (omitting a key only if `n == 0`).
  - `EXTRACTOR_VERSION = "v2-marker-then-last"` in `src/farabi/eval/reasoning.py`.
  - `assign_grouped_splits(items: list[dict], pinned_dev_ids: set[str]) -> list[dict]` in `scripts/prepare_eval_data.py` (drops `live_multiple_1052-79-0`, groups by normalized first user message, pins all `pinned_dev_ids` and their entire prompt groups to `"dev"`).

- [ ] **Step 1: Write failing tests**

Add to `tests/eval/test_toolcall.py`:
- `test_strict_norm_mode_rejects_loose_punctuation_and_dot_underscore_collision`: `"f.o o/b-a*r^"` != `"foo_bar"` and `"math_sqrt"` != `"math.sqrt"` under `norm_mode="strict"`, while equal under `norm_mode="bfcl-loose"`.
- `test_split_toolcall_submetrics_separates_abstention`: 2 active items (`[1.0, 0.0]`) + 2 irrelevance items (`[1.0, 1.0]`) -> `toolcall_overall == 0.75`, `toolcall_exec == 0.5`, `toolcall_abstention == 1.0`.

Add to `tests/eval/test_reasoning.py`:
- `test_marker_answer_beats_trailing_percent`: `"Final answer: 42\n(Wait, I am 100% confident)"` scores `1.0` for gold `"42"`; `"#### 1,234\nconfidence 99%"` scores `1.0` for gold `"1234"`.

Create `tests/eval/test_toolcall_split.py`:
- `test_assign_grouped_splits_zero_leakage_pins_dev_and_drops_bad_item`: two items sharing the same normalized first user message always land in the same split; a group containing a `pinned_dev_id` lands in `"dev"`; `live_multiple_1052-79-0` is removed.
- `test_committed_toolcall_jsonl_if_present_has_zero_leakage`: if `data/eval/toolcall.jsonl` exists, verify zero overlap in normalized first user message between `dev` and `heldout`, and zero non-irrelevance items with empty `gold`.

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/eval/test_toolcall.py tests/eval/test_reasoning.py tests/eval/test_toolcall_split.py -v`
Expected: FAIL on missing `norm_mode`, `split_toolcall_submetrics`, `assign_grouped_splits`, and `test_marker_answer_beats_trailing_percent`.

- [ ] **Step 3: Implement changes**

- In `src/farabi/eval/toolcall.py`: add `NORM_MODES`, pass `norm_mode` into `score_call`/`_call_fits`/`_dict_fits`/`_fits` (skip `_LOOSE` and `. -> _` mapping when `norm_mode == "strict"`), add `run_toolcall(..., norm_mode: str = "bfcl-loose")`, add `split_toolcall_submetrics(items, scores)`.
- In `src/farabi/eval/reasoning.py`: define `EXTRACTOR_VERSION = "v2-marker-then-last"`; check regex `r"(?:####|final answer\s*[:\-])\s*(.+)$"` (last match, case-insensitive, multiline) first; if none matches, fall back to existing last-number/last-letter extraction.
- In `scripts/prepare_eval_data.py`: add `_first_user_key(item)` (lowercased, collapsed whitespace first user message), `BAD_IDS = {"live_multiple_1052-79-0"}`, `assign_grouped_splits(items, pinned_dev_ids)`. Update `main()` to preserve the first 200 historical `dev` IDs if `data/eval/toolcall.jsonl` already exists before overwriting it.

- [ ] **Step 4: Re-split existing `data/eval/toolcall.jsonl` locally (offline, without re-downloading) and run tests**

Run a one-shot python snippet calling `assign_grouped_splits` on existing `data/eval/toolcall.jsonl` (pinning its current first 200 `dev` items), then:
Run: `uv run pytest tests/eval/test_toolcall.py tests/eval/test_reasoning.py tests/eval/test_toolcall_split.py -v`
Expected: PASS (0 overlaps, 0 empty-gold non-irrelevance items).

- [ ] **Step 5: Commit**

```bash
git add src/farabi/eval/toolcall.py src/farabi/eval/reasoning.py scripts/prepare_eval_data.py tests/eval/test_toolcall.py tests/eval/test_reasoning.py tests/eval/test_toolcall_split.py
git commit -m "fix(eval): separate toolcall sub-metrics, add strict norm mode, marker extractor, leak-free split"
```

---

### Task 3: Provenance, kernel fallback detection, total-VRAM helper, transcripts, and CLI wiring

**Files:**
- Create: `src/farabi/eval/provenance.py`
- Modify: `src/farabi/gpu/meter.py`
- Modify: `src/farabi/eval/run.py`
- Modify: `src/farabi/models/hf.py`
- Modify: `src/farabi/cli.py`
- Modify: `experiments/baseline-minicpm5-2b-bf16/card.yaml`
- Create: `tests/eval/test_provenance.py`
- Modify: `tests/gpu/test_meter.py`
- Modify: `tests/eval/test_run.py`
- Modify: `tests/eval/test_run_records.py`

**Interfaces:**
- Produces:
  - `detect_kernel_backends() -> dict[str, str]` returning `{"causal_conv1d": "compiled"|"torch-fallback", "flash_linear_attention": "compiled"|"torch-fallback"}` (via `importlib.util.find_spec`).
  - `collect_git_state(repo_root: Path | None = None) -> dict` returning `{"git_sha": str | None, "git_dirty": bool, "git_diff_hash": str | None}`.
  - `build_provenance(*, parser_mode: str, norm_mode: str, extractor_version: str, decoding: str, thinking: bool, run_kind: str, sandbox_profile: str | None, wall_seconds: float, monotonic_seconds: float, idle_context_mib: float) -> dict`.
  - `VramMeter.idle_context_mib: float` and `VramMeter.total_estimated_mib: float` (computed via `measure_idle_context_mib()` querying `nvidia-smi` when available, defaulting to `None` / `0.0` safely without CUDA).
  - `EvalReport` gains optional fields with defaults so existing positional callers keep working: `sub_metrics: dict[str, float]`, `transcripts: dict[str, list[dict]]`, `provenance: dict`, `wall_seconds: float`, `monotonic_seconds: float`.
  - `save_report(report, model, split, path, *, transcripts_path: Path | None = None)` writes full provenance + `sub_metrics` into JSON and writes per-item JSONL transcripts (default sibling `<stem>.transcripts.jsonl`).
  - CLI `farabi eval` accepts `--parser-mode {strict-v1,xml-pylit-v1}` (default `strict-v1`) and `--norm-mode {bfcl-loose,strict}` (default `bfcl-loose`).

- [ ] **Step 1: Write failing tests**

- `tests/eval/test_provenance.py`:
  - `test_detect_kernel_backends_returns_known_keys`: keys are `{"causal_conv1d", "flash_linear_attention"}`, values in `{"compiled", "torch-fallback"}`.
  - `test_collect_git_state_reports_sha_and_dirty_flag`: in a `tmp_path` git repo, clean repo has `git_dirty is False, git_diff_hash is None`; modifying a tracked file sets `git_dirty is True` and non-empty SHA-256 `git_diff_hash`.
- `tests/gpu/test_meter.py`:
  - `test_vram_meter_exposes_total_estimated_mib`: without CUDA, `meter.peak_mib == 0.0`, `meter.total_estimated_mib == meter.idle_context_mib`.
- `tests/eval/test_run_records.py`:
  - `test_save_report_writes_provenance_submetrics_and_transcripts`: run with `FakeGenerator`, call `save_report(..., tmp_path / "r.json")`, verify `r.json` contains `provenance` (`git_sha`, `git_dirty`, `parser_version`, `extractor_version`, `kernel_backends`, `wall_seconds`, `monotonic_seconds`, `run_kind`), `sub_metrics`, and `r.transcripts.jsonl` has one JSON line per item with keys `{"suite", "id", "raw_text", "malformed", "n_tokens", "seconds", "score"}`.
  - `test_limit_marks_run_kind_screen`: `run_eval(..., limit=1)` sets `report.provenance["run_kind"] == "screen"`.

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/eval/test_provenance.py tests/gpu/test_meter.py tests/eval/test_run_records.py tests/eval/test_run.py -v`
Expected: FAIL on missing module/fields.

- [ ] **Step 3: Implement `provenance.py`, `meter.py`, `run.py`, `hf.py`, `cli.py`, and historical card note**

- In `src/farabi/eval/run.py`: use a lightweight `_RecordingGen` wrapper around `gen` to capture per-item `(raw_text, parsed_calls, malformed, n_tokens, seconds)` without changing the `Generator` Protocol. Pass `wall_seconds` (`time.time()`) and `monotonic_seconds` (`time.monotonic()`). Record `run_kind = "screen" if limit is not None else "full"`.
- In `src/farabi/models/hf.py`: add `parser_mode: str = "strict-v1"` to `HFGenerator.__init__` and call `get_parser(self.format, self.parser_mode)`.
- In `src/farabi/cli.py`: add `--parser-mode` and `--norm-mode`, pass them through `HFGenerator` and `run_eval`.
- In `experiments/baseline-minicpm5-2b-bf16/card.yaml`: append `[historical: dirty_tree / unverified_transcripts]` to `result.notes` without altering measured numbers.

- [ ] **Step 4: Run Phase 0 test suite**

Run: `uv run pytest -m "not gpu" --ignore=tests/eval/sandbox/test_tools.py --ignore=tests/micro/test_train.py -v`
Expected: All Phase 0 tests PASS (note: `test_tasks.py::test_correct_agent_passes_every_family` requires `bwrap`, which may report `Function not implemented` inside restricted CI sandboxes — verify separately on host).

- [ ] **Step 5: Commit**

```bash
git add src/farabi/eval/provenance.py src/farabi/gpu/meter.py src/farabi/eval/run.py src/farabi/models/hf.py src/farabi/cli.py tests/eval/test_provenance.py tests/gpu/test_meter.py tests/eval/test_run_records.py tests/eval/test_run.py
git commit -m "feat(eval): record git/kernel/parser provenance, wall vs monotonic time, and JSONL transcripts"
```

---

## Phase 1 Tasks — `farabi.core` Foundation

### Task 4: Core state, contracts, registry, and event stream (zero HF imports)

**Files:**
- Create: `src/farabi/core/__init__.py`
- Create: `src/farabi/core/state.py`
- Create: `src/farabi/core/contracts.py`
- Create: `src/farabi/core/registry.py`
- Create: `src/farabi/core/events.py`
- Create: `tests/core/test_isolation.py`
- Create: `tests/core/test_state.py`
- Create: `tests/core/test_registry.py`
- Create: `tests/core/test_events.py`

**Interfaces:**
- Produces:
  - `CoreState`: dataclass with `states: dict[str, Any]`, `step: int = 0`, `positions: Tensor | None = None`, `attention_mask: Tensor | None = None`, `halt_probs: dict[str, Tensor]`, `aux_losses: dict[str, Tensor]`; methods `detach() -> CoreState`, `slice_batch(indices: Tensor | slice) -> CoreState`, `memory_bytes() -> int`, `reset() -> CoreState`, `node_state(node_id: str) -> Any`, `set_node_state(node_id: str, value: Any) -> None`.
  - `ExecContext`: dataclass with `mode: Literal["train", "eval", "decode"]`, `seq_len: int`, `causal: bool = True`, `logits_to_keep: int | None = None`.
  - `PrecisionSpec = Literal["fp32", "bf16", "fp8", "int8", "nf4"]`
  - `PlacementSpec = str` (`"cuda:0"`, `"cuda"`, `"cpu"`, `"disk-paged"`)
  - `PluginMeta`: frozen dataclass `(name: str, kind: str, version: str, state_scaling: Literal["none", "O(1)", "O(W)", "O(T)"], supported_precisions: tuple[PrecisionSpec, ...], kernel_reqs: tuple[str, ...], capabilities: tuple[str, ...])` with `.to_dict() -> dict`.
  - Base classes/Protocols: `Encoder`, `SequenceMixer`, `ChannelMixer`, `DepthSchedule`, `MemoryModule`, `Readout`, all dual-mode `forward(x, state, ctx) -> tuple[Tensor, Any]` (for `Encoder`: `forward(tokens, state, ctx) -> tuple[Tensor, Any]`; for `Readout`: `forward(x, state, ctx) -> tuple[dict[str, Tensor], Any]`).
  - `PluginRegistry`: `register(meta: PluginMeta, factory: Callable)`, `get(kind: str, name: str) -> tuple[PluginMeta, Callable]`, `describe(kind: str | None = None) -> list[dict]`.
  - `EventEmitter`: `emit(event_type: str, payload: dict) -> None` writing `{"schema_version": 1, "ts": iso, "type": event_type, "payload": payload}` JSONL lines (thread-safe append).

- [ ] **Step 1: Write failing tests**

- `tests/core/test_isolation.py`: scan all `.py` files under `src/farabi/core/` with `ast.parse` and assert **no** import/from-import references `transformers` or `bitsandbytes`.
- `tests/core/test_state.py`:
  - `test_core_state_mixed_nodes_memory_detach_slice_reset`: `CoreState` holding a KV tensor tuple, a single recurrent tensor, and `None`; verify `memory_bytes()` equals exact sum of unique tensor bytes, `detach()` drops `requires_grad`, `slice_batch(slice(0, 1))` slices batch dim of tensors inside nested tuples/dicts without mutating original, `reset()` clears `states`, `step`, `halt_probs`, `aux_losses`.
- `tests/core/test_registry.py`:
  - `test_registry_register_duplicate_fails_and_describe_is_json_safe`: duplicate `(kind, name)` raises `ValueError`; `json.dumps(reg.describe())` succeeds and includes `state_scaling` and `supported_precisions`.
- `tests/core/test_events.py`:
  - `test_event_emitter_writes_schema_versioned_jsonl`: emits `run_started` and `step_metrics`, reads back valid JSON lines with `schema_version == 1`.

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/core/test_isolation.py tests/core/test_state.py tests/core/test_registry.py tests/core/test_events.py -v`
Expected: FAIL (`ModuleNotFoundError: farabi.core`).

- [ ] **Step 3: Implement `state.py`, `contracts.py`, `registry.py`, `events.py`, and `__init__.py`**

Keep `src/farabi/core/` pure stdlib + PyTorch (`torch`, `dataclasses`, `json`, `threading`, `datetime`, `pathlib`, `typing`). Implement recursive tensor helpers (`_detach_tree`, `_slice_tree`, `_bytes_tree`) in `state.py` handling `Tensor`, `tuple`, `list`, `dict`, and `None`.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/core/test_isolation.py tests/core/test_state.py tests/core/test_registry.py tests/core/test_events.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/farabi/core/ tests/core/
git commit -m "feat(core): add CoreState, dual-mode contracts, plugin registry, and JSONL event emitter"
```

---

### Task 5: Baseline Transformer plugins (dual-mode from day 1)

**Files:**
- Create: `src/farabi/plugins/__init__.py`
- Create: `src/farabi/plugins/encoders/__init__.py`
- Create: `src/farabi/plugins/encoders/byte.py`
- Create: `src/farabi/plugins/mixers/__init__.py`
- Create: `src/farabi/plugins/mixers/softmax_attn.py`
- Create: `src/farabi/plugins/channels/__init__.py`
- Create: `src/farabi/plugins/channels/mlp.py`
- Create: `src/farabi/plugins/depth/__init__.py`
- Create: `src/farabi/plugins/depth/sequential.py`
- Create: `src/farabi/plugins/readouts/__init__.py`
- Create: `src/farabi/plugins/readouts/lm_head.py`
- Create: `tests/plugins/test_transformer_baseline.py`

**Interfaces:**
- Consumes: `farabi.core.contracts`, `farabi.core.state`, `farabi.core.registry`.
- Produces (registered on default `REGISTRY` via `register_builtin_plugins()`):
  - `encoder/byte`: `ByteEncoder(vocab_size: int = 256, d_model: int = 256, max_seq_len: int = 8192)` — sinusoidal positional encoding using `state.step` offset when decoding incrementally.
  - `mixer/softmax_attn`: `SoftmaxAttention(d_model: int, n_heads: int, n_kv_heads: int | None = None, bias: bool = False)` — pre-norm causal self-attention with GQA support; `state_scaling="O(T)"`; supports `state=None` (no KV allocation) and cached `(k, v)` incremental decode.
  - `channel/mlp`: `DenseMLP(d_model: int, expansion: int = 4, activation: Literal["gelu", "swiglu"] = "gelu")` — pre-norm residual MLP; `state_scaling="none"`.
  - `depth/sequential`: `SequentialSchedule(steps: list[str])` — runs named nodes in order passing per-node state inside `CoreState`.
  - `readout/lm_head`: `LMHead(d_model: int, vocab_size: int, tied_weight: nn.Parameter | None = None)` — applies final `LayerNorm`, honors `ctx.logits_to_keep`, returns `({"logits": logits}, None)`.

- [ ] **Step 1: Write failing tests in `tests/plugins/test_transformer_baseline.py`**

- `test_softmax_attn_full_vs_incremental_parity`: random `(2, 12, 64)` input, `n_heads=4, n_kv_heads=2`; compare `forward(x, None, train_ctx)` against prefilling `x[:, :5]` then stepping 1 token at a time (`x[:, t:t+1]`) with carried KV state — `torch.allclose(..., atol=1e-5, rtol=1e-5)`.
- `test_softmax_attn_state_none_supports_backward`: `loss = attn(x, None, ctx)[0].sum(); loss.backward()` succeeds with finite grads.
- `test_dense_mlp_gelu_and_swiglu_shapes_and_backward`: both activations preserve `(B, T, D)` and produce finite grads.
- `test_lm_head_logits_to_keep_slices_before_matmul`: with `logits_to_keep=1`, output shape is `(B, 1, V)` matching last slice of full `(B, T, V)`.
- `test_byte_encoder_positions_match_incremental`: token sequence `0..7` full vs. `0..3` then `4..7` with carried step offset matches `atol=1e-5`.

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/plugins/test_transformer_baseline.py -v`
Expected: FAIL (`ModuleNotFoundError: farabi.plugins`).

- [ ] **Step 3: Implement the 5 baseline plugins and `register_builtin_plugins()`**

Keep each plugin focused and clean:
- `softmax_attn.py`: pre-norm (`nn.LayerNorm`), `q_proj`/`k_proj`/`v_proj`/`o_proj` (supporting GQA `n_kv_heads`), `F.scaled_dot_product_attention(..., is_causal=...)` for `state=None` / single-pass prefill and explicit causal mask for cached multi-token decode where `q_len > 1` and `past_len > 0`.
- `mlp.py`: pre-norm `LayerNorm`, GELU 2-layer or SwiGLU 3-layer (`gate_proj`, `up_proj`, `down_proj`).
- `lm_head.py`: slice `x = x[:, -ctx.logits_to_keep:, :]` *before* linear projection when `ctx.logits_to_keep` is set.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/plugins/test_transformer_baseline.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/farabi/plugins/ tests/plugins/
git commit -m "feat(plugins): add dual-mode Transformer baseline plugins (byte, softmax_attn, mlp, sequential, lm_head)"
```

---

### Task 6: `HardwareProfile`, fail-loud validator, and memory estimator

**Files:**
- Create: `src/farabi/profiles/__init__.py`
- Create: `src/farabi/profiles/schema.py`
- Create: `src/farabi/profiles/estimate.py`
- Create: `profiles/8gb-laptop.yaml`
- Create: `profiles/16gb-consumer.yaml`
- Create: `profiles/24gb-workstation.yaml`
- Create: `profiles/48gb-gpu.yaml`
- Create: `profiles/80gb-h100.yaml`
- Create: `profiles/multi-gpu-template.yaml`
- Create: `tests/profiles/test_profiles.py`

**Interfaces:**
- Produces:
  - `HardwareProfile`: dataclass `(id: str, vram_total_mib: int, torch_usable_mib: int | None, idle_context_mib: int, vram_budget_mib: int, ram_gb: float, target_context: int, allow_cpu_offload: bool, num_gpus: int = 1, measured: bool = False)`.
  - `load_profile(path: Path) -> HardwareProfile`
  - `MemoryEstimate`: dataclass `(weights_mib: float, state_mib: float, transient_mib: float, idle_context_mib: float, total_estimated_mib: float, fits: bool, breakdown: dict[str, float])`.
  - `SUPPORTED_LIVE_MODES`: frozenset of `(precision, placement_kind, mode)` allowed in Phase 1: `("fp32", "cuda", "train"|"eval"|"decode")`, `("bf16", "cuda", "train"|"eval"|"decode")`, `("fp32", "cpu", "train"|"eval"|"decode")`, `("bf16", "cpu", "train"|"eval"|"decode")`.
  - `validate_precision_placement(nodes: dict, mode: str, allow_cpu_offload: bool) -> list[str]` (returns human-readable errors; rejects `fp8`, `int8`, `nf4`, `disk-paged`, and `cpu` offload when disallowed).
  - `estimate_graph_memory(spec: dict, profile: HardwareProfile, batch_size: int = 1, seq_len: int | None = None) -> MemoryEstimate`.

- [ ] **Step 1: Write failing tests in `tests/profiles/test_profiles.py`**

- `test_load_all_shipped_profiles`: loads all 6 YAML files in `profiles/`; asserts `8gb-laptop.yaml` has `vram_total_mib == 8151`, `torch_usable_mib == 8123`, `idle_context_mib == 550`, `vram_budget_mib == 7500`, `ram_gb == 15.3`, `target_context == 8192`, `measured is True`; the other 5 have `measured is False`.
- `test_validate_rejects_unimplemented_precision_and_placement`: `fp8`, `int8`, `nf4` (Phase 1 train/infer), and `disk-paged` all produce explicit error messages naming the node ID and tuple; `cpu` fails if `allow_cpu_offload is False`.
- `test_estimate_graph_memory_flags_total_vram_over_budget`: a graph whose `weights + state + transient = 7100 MiB` on `8gb-laptop` (`idle_context_mib=550`) produces `total_estimated_mib == 7650.0` and `fits is False` (total exceeds `7500` even though reserved peak alone is under `7500`).

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/profiles/test_profiles.py -v`
Expected: FAIL (`ModuleNotFoundError: farabi.profiles`).

- [ ] **Step 3: Implement `schema.py`, `estimate.py`, and the 6 YAML files in `profiles/`**

Keep byte estimation transparent and formula-based (`fp32=4`, `bf16=2`, `fp8=1`, `int8=1`, `nf4=0.5625` bytes/param for estimation; `SUPPORTED_LIVE_MODES` blocks unimplemented execution separately).

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/profiles/test_profiles.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/farabi/profiles/ profiles/ tests/profiles/
git commit -m "feat(profiles): add HardwareProfile YAML specs, total-VRAM estimator, and fail-loud validator"
```

---

### Task 7: `GraphSpec`, `ModularModel`, dual-mode execution, and baseline YAML

**Files:**
- Create: `src/farabi/core/graph.py`
- Create: `configs/graphs/micro-transformer-baseline.yaml`
- Create: `tests/core/test_graph_and_parity.py`

**Interfaces:**
- Consumes: `farabi.core.state`, `farabi.core.contracts`, `farabi.core.registry`, `farabi.plugins.register_builtin_plugins`, `farabi.profiles`.
- Produces:
  - `NodeSpec`: dataclass `(plugin: str, kind: str, config: dict, precision: PrecisionSpec, placement: PlacementSpec)`.
  - `GraphSpec`: dataclass `(schema_version: int, id: str, description: str, license: str, origin: Literal["scratch", "transplant", "distilled"], target_profile: str, encoder: NodeSpec, nodes: dict[str, NodeSpec], depth_schedule: dict, memory: NodeSpec | None, readouts: dict[str, NodeSpec])`; methods `load_graph_spec(path: Path) -> GraphSpec`, `save_graph_spec(spec: GraphSpec, path: Path) -> None`, `to_dict() -> dict`.
  - `validate_graph(spec: GraphSpec, profile: HardwareProfile, *, mode: str = "eval", registry: PluginRegistry = REGISTRY) -> list[str]` (checks plugin existence, schedule node refs, missing precision/placement, `SUPPORTED_LIVE_MODES`, and `estimate_graph_memory(...).fits`).
  - `ModularModel(nn.Module)`: constructed via `build_model(spec: GraphSpec, *, mode: str = "eval", registry: PluginRegistry = REGISTRY, profile: HardwareProfile | None = None) -> ModularModel`; methods `forward(tokens: Tensor, state: CoreState | None = None, ctx: ExecContext | None = None) -> tuple[dict[str, Tensor], CoreState | None]`, `count_params() -> dict[str, int]` returning `{"distinct": int, "active_per_token": int}` (distinct counts shared weights once; active counts references inside `depth_schedule`).

- [ ] **Step 1: Write failing tests in `tests/core/test_graph_and_parity.py`**

- `test_graph_spec_round_trip_yaml`: loads `configs/graphs/micro-transformer-baseline.yaml`, saves to `tmp_path`, reloads equal dict.
- `test_graph_missing_precision_or_bad_node_ref_fails_validation`: omitting `precision` on any node or pointing `depth_schedule.steps` at an unknown node fails `validate_graph()` before allocation.
- `test_modular_model_full_vs_incremental_decode_parity`: builds tiny Transformer (`d_model=64, 2 layers, n_heads=4, n_kv_heads=2`), compares full-sequence `logits` (`state=None`) on 10 tokens against prefill(4) + 6 single-token cached steps — `torch.allclose(..., atol=1e-5, rtol=1e-5)`.
- `test_shared_node_counts_distinct_once_and_active_twice`: schedule referencing the same mixer/channel node twice yields `active_per_token > distinct` for that node's weights.
- `test_logits_to_keep_matches_last_token_logits`: `ExecContext("eval", seq_len=10, logits_to_keep=1)` matches `full[:, -1:, :]`.

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/core/test_graph_and_parity.py -v`
Expected: FAIL (`ModuleNotFoundError: farabi.core.graph`).

- [ ] **Step 3: Implement `src/farabi/core/graph.py` and `configs/graphs/micro-transformer-baseline.yaml`**

Explicitly enforce:
- `build_model()` runs `validate_graph()` whenever `profile` is provided (and always runs precision/placement/plugin/ref checks before allocating parameters).
- `tied_from` option in `readouts.lm_head.config` binds `lm_head` weight to `encoder.embed.weight`.
- Keep `src/farabi/core/graph.py` free of `transformers`/`bitsandbytes` imports (Task 4's `test_isolation.py` verifies it).

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/core/test_graph_and_parity.py tests/core/test_isolation.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/farabi/core/graph.py configs/graphs/micro-transformer-baseline.yaml tests/core/test_graph_and_parity.py
git commit -m "feat(core): add GraphSpec YAML schema, validator, ModularModel, and baseline config"
```

---

### Task 8: Pre-flight smoke gate, `GraphSpec` scratch trainer, `farabi micro` bridge, and `farabi graph validate` CLI

**Files:**
- Create: `src/farabi/train/__init__.py`
- Create: `src/farabi/train/smoke.py`
- Create: `src/farabi/train/scratch.py`
- Modify: `src/farabi/micro/blocks.py`
- Modify: `src/farabi/micro/train.py`
- Modify: `src/farabi/cli.py`
- Create: `tests/train/test_smoke_and_scratch.py`
- Create: `tests/test_cli_graph.py`

**Interfaces:**
- Consumes: `farabi.core.graph`, `farabi.core.events`, `farabi.profiles`, `farabi.gpu.meter`, `farabi.gpu.queue`.
- Produces:
  - `run_preflight_smoke(model: ModularModel, sample_tokens: Tensor, *, device: str, train_len: int, val_len: int) -> dict` verifying shapes, finite loss, backward finite grads, device placement, and zero split overlap (`val_start >= train_end`).
  - `ScratchConfig`, `ScratchResult`, `train_graph_scratch(spec: GraphSpec, cfg: ScratchConfig, *, profile: HardwareProfile, card_path: Path | None = None, events_path: Path | None = None) -> ScratchResult`.
  - CLI command `farabi graph validate --graph <path> --profile <path> [--mode train|eval|decode]` returning exit code `0` with JSON summary (`valid: true, estimate: {...}`) or exit code `1` with structured errors.
  - `farabi micro` remains backward-compatible with existing CLI args (`--block`, `--d-model`, `--layers`, `--heads`, `--loops`, `--data`, `--minutes`, `--steps`, `--device`, `--card`) while delegating the `baseline` block to `GraphSpec` + `ModularModel` when `loops == 1` (keeping `loops > 1` working until Plan 2 registers `damped_loop`).

- [ ] **Step 1: Write failing tests**

- `tests/train/test_smoke_and_scratch.py`:
  - `test_preflight_smoke_passes_on_cpu_baseline`: returns `{"ok": True, "loss": ..., "finite_grads": True}`.
  - `test_train_graph_scratch_emits_events_and_records_distinct_and_active_params`: trains 5 steps on a synthetic temp byte file on CPU with `events_path`; asserts `math.isfinite(r.val_loss)`, `r.steps == 5`, events JSONL contains `run_started`, `preflight_result`, `step_metrics`, `run_finished`.
- `tests/test_cli_graph.py`:
  - `test_cli_graph_validate_accepts_baseline_and_rejects_fp8`: `configs/graphs/micro-transformer-baseline.yaml` + `profiles/8gb-laptop.yaml` exits `0` with JSON containing `total_estimated_mib`; a copy with `precision: fp8` exits `1` listing `fp8`.

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/train/test_smoke_and_scratch.py tests/test_cli_graph.py -v`
Expected: FAIL (`ModuleNotFoundError: farabi.train`).

- [ ] **Step 3: Implement `smoke.py`, `scratch.py`, `cli.py` `graph validate`, and minimal `micro/train.py` bridge**

- In `train/scratch.py`: run `validate_graph()` and `run_preflight_smoke()` before entering the training loop; emit JSONL events via `EventEmitter`; record `distinct` and `active_per_token` params, `val_loss`, `wall_seconds`, `monotonic_seconds`, and `hardware_profile()` on the card.
- In `cli.py`: register `graph` subparser with `validate` subcommand.

- [ ] **Step 4: Run full CPU verification suite**

Run: `uv run pytest -m "not gpu" --ignore=tests/eval/sandbox/test_tools.py -q`
Expected: All Phase 0 & 1 tests PASS (note any `bwrap`-specific `test_tasks.py::test_correct_agent_passes_every_family` environment error separately if running inside a namespace-restricted container).

- [ ] **Step 5: Commit**

```bash
git add src/farabi/train/ src/farabi/micro/blocks.py src/farabi/micro/train.py src/farabi/cli.py tests/train/ tests/test_cli_graph.py
git commit -m "feat(train,cli): add pre-flight smoke gate, GraphSpec scratch trainer, and farabi graph validate"
```

---

## Self-Review Check (Completed)

- **Spec coverage:** Phase 0 (provenance, transcripts, kernel fallback detection, `strict-v1`/`xml-pylit-v1`, unclosed param drops, `toolcall_exec`/`toolcall_abstention`, marker-then-last reasoning extractor, leak-free `toolcall.jsonl` re-split, `screen` label, historical card tag) → Tasks 1–3. Phase 1 (`farabi.core` zero-HF boundary, dual-mode `CoreState`, contracts, registry, JSONL events, baseline Transformer plugins, `HardwareProfile`s with total-VRAM accounting + fail-loud validation, `GraphSpec`/`ModularModel`, smoke gate, scratch trainer, `farabi graph validate`) → Tasks 4–8. Phases 2–4 explicitly broken out as Plans 2–4 per Scope Check.
- **Type consistency:** `CoreState`, `ExecContext`, `PluginMeta`, `NodeSpec`, `GraphSpec`, `HardwareProfile`, `MemoryEstimate`, `ModularModel`, `PARSER_MODES`, `NORM_MODES`, `EXTRACTOR_VERSION`, `SUPPORTED_LIVE_MODES` match across all tasks and Interfaces blocks.
- **Review Focus:** All 5 high-risk failure modes have concrete tests pinned in Tasks 1, 2, 3, 6, 7, and 8.
- **Sandbox invariant:** `src/farabi/eval/sandbox/tools.py` and `tests/eval/sandbox/test_tools.py` untouched.
