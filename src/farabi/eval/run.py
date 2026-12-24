"""`farabi eval`: run suites on one model inside one GPU slot and one VRAM meter.

data_dir holds one file per suite:
  toolcall.jsonl   items in the format of farabi.eval.toolcall
  reasoning.jsonl  items in the format of farabi.eval.reasoning
  sandbox.json     {"n_tasks": int, "seeds": [int, ...]}; every task is run once per seed.
                   The task set comes from generate_tasks(0, n) for dev and (1000, n) for heldout.
  ml_workflow.json {"n_tasks": int, "seeds": [int, ...]}; runs inside the isolated `ml_bwrap` profile.
"""

import json
import math
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Callable, Literal

from farabi.cards.schema import Result, load_card, record_result, require_registration
from farabi.eval.formats import PARSER_MODES
from farabi.eval.ml_workflow import (
    MLSandbox,
    ML_HELDOUT_FROM_SEED,
    ML_SANDBOX_PROFILE,
    generate_ml_tasks,
    run_ml_task,
)
from farabi.eval.provenance import build_provenance
from farabi.eval.reasoning import EXTRACTOR_VERSION, load_reasoning, run_reasoning
from farabi.eval.sandbox.loop import run_task
from farabi.eval.sandbox.tools import Sandbox
from farabi.eval.sandbox.tasks import HELDOUT_FROM_SEED, generate_tasks
from farabi.eval.toolcall import (
    NORM_MODES,
    SPLITS,
    load_items,
    run_toolcall,
    split_toolcall_submetrics,
)
from farabi.eval.types import GenResult, Generator, ModelLoadError
from farabi.gpu.profile import hardware_profile
from farabi.gpu.meter import VramMeter, tokens_per_second
from farabi.gpu.queue import DEFAULT_LOCK, gpu_slot

SUITES = ("toolcall", "sandbox", "reasoning", "ml_workflow")
STDLIB_SANDBOX_PROFILE = "stdlib-bwrap-v1"
HELDOUT_LOG = Path("experiments") / "heldout_log.jsonl"  # relative to the working directory
LOCK_PATH = DEFAULT_LOCK  # read at call time, so tests can point it elsewhere


class HeldOutRefused(Exception):
    """A held-out split was asked for without final=True."""


@dataclass
class EvalReport:
    scores: dict[str, list[float]]
    means: dict[str, float]
    peak_vram_mib: float
    tokens_per_s: float
    gpu_hours: float
    status: Literal["ok", "failed"]
    notes: str = ""  # the failure reason when status is "failed"
    sub_metrics: dict[str, float] = field(default_factory=dict)
    transcripts: dict[str, list[dict]] = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    wall_seconds: float = 0.0
    monotonic_seconds: float = 0.0


class _RecordingGen:
    """Passes generate() through, adding up totals and capturing per-call records."""

    def __init__(self, gen: Generator) -> None:
        self.gen = gen
        self.name = gen.name
        self.n_tokens = 0
        self.seconds = 0.0
        self.records: list[dict] = []

    def generate(self, messages, tools, max_new_tokens, seed) -> GenResult:
        r = self.gen.generate(messages, tools, max_new_tokens, seed)
        if not math.isfinite(r.seconds) or r.seconds < 0:
            raise ValueError(f"invalid generation seconds: {r.seconds}")
        self.n_tokens += r.n_tokens
        self.seconds += r.seconds
        self.records.append({
            "raw_text": r.text,
            "parsed_calls": r.tool_calls,
            "malformed": r.malformed,
            "n_tokens": r.n_tokens,
            "seconds": r.seconds,
        })
        return r


def _load_suite(suite: str, split: str, data_dir: Path):
    if suite == "toolcall":
        items = load_items(data_dir / "toolcall.jsonl", split)
    elif suite == "reasoning":
        items = load_reasoning(data_dir / "reasoning.jsonl", split)
    else:
        cfg = json.loads((data_dir / f"{suite}.json").read_text())
        seeds = cfg["seeds"]
        if (not isinstance(seeds, list) or any(type(seed) is not int for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("seeds must be a list of distinct integers")
        generate, heldout = (
            (generate_tasks, HELDOUT_FROM_SEED) if suite == "sandbox"
            else (generate_ml_tasks, ML_HELDOUT_FROM_SEED)
        )
        tasks = generate(heldout if split == "heldout" else 0, cfg["n_tasks"])
        items = [(task, seed) for task in tasks for seed in seeds]
    if not items:
        raise ValueError(f"suite {suite!r} has no {split} items in {data_dir}")
    return items


def _serialize_calls(calls) -> list[dict]:
    return [{"name": c.name, "arguments": c.arguments} for c in calls]


def _card_has_protected_result(card_path: Path) -> bool:
    existing = load_card(card_path).result
    return (
        existing is not None
        and existing.status in ("measured", "win", "tie", "loss")
        and any(not k.startswith("screen/") for k in existing.scores)
    )


def _run_suite(
    suite: str, gen: _RecordingGen, items, norm_mode: str
) -> tuple[list[float], list[dict], dict[str, float]]:
    if suite == "toolcall":
        before = len(gen.records)
        scores = run_toolcall(gen, items, seed=0, norm_mode=norm_mode)
        calls = gen.records[before:]
        transcripts = [
            {
                "suite": "toolcall",
                "id": item["id"],
                "raw_text": call["raw_text"],
                "parsed_calls": _serialize_calls(call["parsed_calls"]),
                "malformed": call["malformed"],
                "n_tokens": call["n_tokens"],
                "seconds": call["seconds"],
                "score": score,
            }
            for item, call, score in zip(items, calls, scores)
        ]
        return scores, transcripts, split_toolcall_submetrics(items, scores)
    if suite == "reasoning":
        before = len(gen.records)
        scores = run_reasoning(gen, items, seed=0)
        calls = gen.records[before:]
        transcripts = [
            {
                "suite": "reasoning",
                "id": item["id"],
                "raw_text": call["raw_text"],
                "parsed_calls": _serialize_calls(call["parsed_calls"]),
                "malformed": call["malformed"],
                "n_tokens": call["n_tokens"],
                "seconds": call["seconds"],
                "score": score,
            }
            for item, call, score in zip(items, calls, scores)
        ]
        return scores, transcripts, {}
    scores = []
    transcripts = []
    runner = run_ml_task if suite == "ml_workflow" else run_task
    for task, seed in items:
        before = len(gen.records)
        task_run = runner(gen, task, seed)
        score = float(task_run.success)
        calls = gen.records[before:]
        scores.append(score)
        turns = []
        for idx, c in enumerate(calls):
            tool_results = (
                task_run.turn_events[idx]["tool_results"]
                if idx < len(task_run.turn_events)
                else []
            )
            turns.append({
                "raw_text": c["raw_text"],
                "parsed_calls": _serialize_calls(c["parsed_calls"]),
                "tool_results": tool_results,
                "malformed": c["malformed"],
                "n_tokens": c["n_tokens"],
                "seconds": c["seconds"],
            })
        all_calls = [pc for t in turns for pc in t["parsed_calls"]]
        tool_errors = [tr for t in turns for tr in t["tool_results"] if tr.get("is_error")]
        transcripts.append({
            "suite": suite,
            "id": f"{task.id}:seed={seed}",
            "raw_text": calls[-1]["raw_text"] if calls else "",
            "parsed_calls": all_calls,
            "tool_errors": tool_errors,
            "turns": turns,
            "malformed": any(c["malformed"] for c in calls) or task_run.malformed_calls > 0,
            "n_tokens": sum(c["n_tokens"] for c in calls),
            "seconds": sum(c["seconds"] for c in calls),
            "score": score,
        })
    return scores, transcripts, {}


def run_eval(
    gen_factory: Callable[[], Generator],
    suites: list[str],
    split: str,
    final: bool,
    card_path: Path | None,
    data_dir: Path,
    limit: int | None = None,
    parser_mode: str | None = None,
    norm_mode: str = "bfcl-loose",
) -> EvalReport:
    """Score one model on the suites. A held-out split needs final=True and is logged.

    Data and the card are read before the model is loaded, so a bad file fails fast. A
    ModelLoadError from the factory gives status "failed" and, with a card, a failed Result on it.
    """
    unknown = [s for s in suites if s not in SUITES]
    if unknown or not suites:
        raise ValueError(f"unknown suites {unknown}; choose from {SUITES}")
    if len(set(suites)) != len(suites):
        raise ValueError("duplicate evaluation suites")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    if parser_mode is not None and parser_mode not in PARSER_MODES:
        raise ValueError(f"unknown parser_mode {parser_mode!r}; expected one of {PARSER_MODES}")
    if norm_mode not in NORM_MODES:
        raise ValueError(f"unknown norm_mode {norm_mode!r}; expected one of {NORM_MODES}")
    if split == "heldout" and not final:
        raise HeldOutRefused("the held-out split is only for final runs; pass final=True (--final)")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    data = {s: _load_suite(s, split, Path(data_dir))[:limit] for s in suites}
    card_id = None
    if card_path is not None:
        card = load_card(card_path)
        require_registration(card)
        card_id = card.id
    run_kind = "screen" if limit is not None else "full"
    sandbox_profiles: dict[str, str] = {}
    if "sandbox" in suites:
        sandbox_profiles["sandbox"] = STDLIB_SANDBOX_PROFILE
    if "ml_workflow" in suites:
        sandbox_profiles["ml_workflow"] = ML_SANDBOX_PROFILE
    if len(sandbox_profiles) == 1:
        sandbox_profile: str | None = next(iter(sandbox_profiles.values()))
    elif len(sandbox_profiles) > 1:
        sandbox_profile = "+".join(sandbox_profiles.values())
    else:
        sandbox_profile = None

    scores: dict[str, list[float]] = {}
    sub_metrics: dict[str, float] = {}
    transcripts: dict[str, list[dict]] = {}
    failure, gen = None, None
    decoding = "unknown"
    thinking = False
    resolved_parser_mode = parser_mode if parser_mode is not None else "strict-v1"
    with gpu_slot(f"eval:{split}:{','.join(suites)}", lock_path=LOCK_PATH), VramMeter() as meter:
        wall_start = time.time()
        mono_start = time.monotonic()
        try:
            if "sandbox" in suites:
                with tempfile.TemporaryDirectory() as root:
                    try:
                        probe = Sandbox(Path(root)).run_python("print('stdlib-ready')")
                    except (OSError, RuntimeError) as exc:
                        probe = str(exc)
                if probe.strip() != "stdlib-ready":
                    sandbox_profiles.clear()
                    sandbox_profile = None
                    raise ModelLoadError(f"stdlib bwrap startup failed: {probe[:1000]}")
            if "ml_workflow" in suites:
                with tempfile.TemporaryDirectory() as root:
                    probe = MLSandbox(Path(root)).run_python(
                        "import os, numpy as np, torch\n"
                        "assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and not torch.cuda.is_available()\n"
                        "assert np.arange(4).sum() == 6 and torch.ones(2).sum().item() == 2\n"
                        "print('ml-ready')"
                    )
                if probe.strip() != "ml-ready":
                    sandbox_profiles.clear()
                    sandbox_profile = None
                    raise ModelLoadError(f"ml_bwrap startup failed: {probe[:1000]}")
            raw_gen = gen_factory()
            decoding = getattr(raw_gen, "decoding", "unknown")
            thinking = bool(getattr(raw_gen, "thinking", False))
            gen_parser_mode = getattr(raw_gen, "parser_mode", None)
            if (
                parser_mode is not None
                and gen_parser_mode is not None
                and parser_mode != gen_parser_mode
            ):
                raise ValueError(
                    f"parser_mode mismatch: run_eval got {parser_mode!r}, "
                    f"generator reports {gen_parser_mode!r}"
                )
            resolved_parser_mode = (
                parser_mode
                if parser_mode is not None
                else (gen_parser_mode if gen_parser_mode is not None else "strict-v1")
            )
            if resolved_parser_mode not in PARSER_MODES:
                raise ValueError(
                    f"unknown parser_mode {resolved_parser_mode!r}; expected one of {PARSER_MODES}"
                )
            gen = _RecordingGen(raw_gen)
        except ModelLoadError as e:
            failure = str(e)
        if gen is not None:
            if split == "heldout":
                _log_heldout(gen.name, card_id)
            try:
                for suite in suites:
                    suite_scores, suite_transcripts, suite_subs = _run_suite(
                        suite, gen, data[suite], norm_mode
                    )
                    scores[suite] = suite_scores
                    transcripts[suite] = suite_transcripts
                    sub_metrics.update(suite_subs)
            except Exception as e:  # e.g. CUDA out of memory at long context: leave a record, then fail loudly
                if card_path is not None and not (
                    run_kind == "screen" and _card_has_protected_result(card_path)
                ):
                    hours = (time.monotonic() - mono_start) / 3600
                    record_result(card_path, Result(
                        "failed", {}, None, None, hours, f"{gen.name}: {type(e).__name__}: {e}", None,
                        hardware_profile(),
                    ))
                raise
        monotonic_seconds = time.monotonic() - mono_start
        wall_seconds = time.time() - wall_start
        gpu_hours = monotonic_seconds / 3600

    provenance = build_provenance(
        parser_mode=resolved_parser_mode,
        norm_mode=norm_mode,
        extractor_version=EXTRACTOR_VERSION,
        decoding=decoding,
        thinking=thinking,
        run_kind=run_kind,
        sandbox_profile=sandbox_profile,
        sandbox_profiles=sandbox_profiles or None,
        wall_seconds=wall_seconds,
        monotonic_seconds=monotonic_seconds,
        idle_context_mib=meter.idle_context_mib,
    )

    if failure is not None:
        report = EvalReport(
            {},
            {},
            meter.peak_mib,
            0.0,
            gpu_hours,
            "failed",
            failure,
            provenance=provenance,
            wall_seconds=wall_seconds,
            monotonic_seconds=monotonic_seconds,
        )
        if card_path is not None:
            if run_kind == "screen" and _card_has_protected_result(card_path):
                report.notes = (
                    (report.notes + "; " if report.notes else "")
                    + "screen run did not overwrite existing full result on card"
                )
            else:
                record_result(card_path, Result("failed", {}, meter.peak_mib, None, gpu_hours, failure, None, hardware_profile()))
        return report
    report = EvalReport(
        scores,
        {s: fmean(v) for s, v in scores.items()},
        meter.peak_mib,
        tokens_per_second(gen.n_tokens, gen.seconds),
        gpu_hours,
        "ok",
        sub_metrics=sub_metrics,
        transcripts=transcripts,
        provenance=provenance,
        wall_seconds=wall_seconds,
        monotonic_seconds=monotonic_seconds,
    )
    if card_path is not None:
        if run_kind == "screen" and _card_has_protected_result(card_path):
            report.notes = (
                (report.notes + "; " if report.notes else "")
                + "screen run did not overwrite existing full result on card"
            )
        else:
            prefix = "screen/" if run_kind == "screen" else ""
            note_prefix = "[screen] " if run_kind == "screen" else ""
            # Numbers without a verdict: win/tie/loss comes from a paired comparison with the baseline.
            record_result(card_path, Result(
                "measured", {f"{prefix}{split}/{s}": m for s, m in report.means.items()}, report.peak_vram_mib,
                report.tokens_per_s, gpu_hours, f"{note_prefix}{gen.name}; verdict needs a paired comparison", None,
                hardware_profile(),
            ))
    return report


def save_report(
    report: EvalReport,
    model: str,
    split: str,
    path: Path,
    *,
    transcripts_path: Path | None = None,
) -> None:
    """Write the full report JSON and per-item JSONL transcripts for comparison and auditing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tpath = Path(transcripts_path) if transcripts_path is not None else path.with_suffix(".transcripts.jsonl")
    tpath.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(entry)
        for entries in report.transcripts.values()
        for entry in entries
    ]
    tpath.write_text("\n".join(lines) + ("\n" if lines else ""))
    path.write_text(json.dumps({
        "model": model,
        "split": split,
        "status": report.status,
        "notes": report.notes,
        "scores": report.scores,
        "sub_metrics": report.sub_metrics,
        "means": report.means,
        "peak_vram_mib": report.peak_vram_mib,
        "tokens_per_s": report.tokens_per_s,
        "gpu_hours": report.gpu_hours,
        "wall_seconds": report.wall_seconds,
        "monotonic_seconds": report.monotonic_seconds,
        "provenance": report.provenance,
        "transcripts_path": str(tpath),
        "hardware": hardware_profile(),
    }, indent=2))


def _log_heldout(model: str, card_id: str | None) -> None:
    HELDOUT_LOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {"time": datetime.now(timezone.utc).isoformat(), "model": model, "card_id": card_id}
    with HELDOUT_LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")
