"""`farabi eval`: run suites on one model inside one GPU slot and one VRAM meter.

data_dir holds one file per suite:
  toolcall.jsonl   items in the format of farabi.eval.toolcall
  reasoning.jsonl  items in the format of farabi.eval.reasoning
  sandbox.json     {"n_tasks": int, "seeds": [int, ...]}; every task is run once per seed.
                   The task set comes from generate_tasks(0, n) for dev and (1000, n) for heldout.
"""

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Callable, Literal

from farabi.cards.schema import Result, load_card, record_result
from farabi.eval.reasoning import load_reasoning, run_reasoning
from farabi.eval.sandbox.loop import run_task
from farabi.eval.sandbox.tasks import HELDOUT_FROM_SEED, generate_tasks
from farabi.eval.toolcall import SPLITS, load_items, run_toolcall
from farabi.eval.types import GenResult, Generator, ModelLoadError
from farabi.gpu.profile import hardware_profile
from farabi.gpu.meter import VramMeter, tokens_per_second
from farabi.gpu.queue import DEFAULT_LOCK, gpu_slot

SUITES = ("toolcall", "sandbox", "reasoning")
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


class _Counted:
    """Passes generate() through and adds up tokens and generation seconds."""

    def __init__(self, gen: Generator) -> None:
        self.gen, self.name, self.n_tokens, self.seconds = gen, gen.name, 0, 0.0

    def generate(self, messages, tools, max_new_tokens, seed) -> GenResult:
        r = self.gen.generate(messages, tools, max_new_tokens, seed)
        self.n_tokens += r.n_tokens
        self.seconds += r.seconds
        return r


def _load_suite(suite: str, split: str, data_dir: Path):
    if suite == "toolcall":
        items = load_items(data_dir / "toolcall.jsonl", split)
    elif suite == "reasoning":
        items = load_reasoning(data_dir / "reasoning.jsonl", split)
    else:
        cfg = json.loads((data_dir / "sandbox.json").read_text())
        tasks = generate_tasks(HELDOUT_FROM_SEED if split == "heldout" else 0, cfg["n_tasks"])
        items = [(task, seed) for task in tasks for seed in cfg["seeds"]]
    if not items:
        raise ValueError(f"suite {suite!r} has no {split} items in {data_dir}")
    return items


def _run_suite(suite: str, gen: Generator, items) -> list[float]:
    if suite == "toolcall":
        return run_toolcall(gen, items, seed=0)
    if suite == "reasoning":
        return run_reasoning(gen, items, seed=0)
    return [float(run_task(gen, task, seed).success) for task, seed in items]


def run_eval(
    gen_factory: Callable[[], Generator],
    suites: list[str],
    split: str,
    final: bool,
    card_path: Path | None,
    data_dir: Path,
    limit: int | None = None,
) -> EvalReport:
    """Score one model on the suites. A held-out split needs final=True and is logged.

    Data and the card are read before the model is loaded, so a bad file fails fast. A
    ModelLoadError from the factory gives status "failed" and, with a card, a failed Result on it.
    """
    unknown = [s for s in suites if s not in SUITES]
    if unknown or not suites:
        raise ValueError(f"unknown suites {unknown}; choose from {SUITES}")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    if split == "heldout" and not final:
        raise HeldOutRefused("the held-out split is only for final runs; pass final=True (--final)")
    # Data files are stored in a fixed shuffled order, so the first `limit` items are a fair sample.
    data = {s: _load_suite(s, split, Path(data_dir))[:limit] for s in suites}
    card_id = load_card(card_path).id if card_path is not None else None

    scores: dict[str, list[float]] = {}
    failure, gen = None, None
    with gpu_slot(f"eval:{split}:{','.join(suites)}", lock_path=LOCK_PATH), VramMeter() as meter:
        start = time.monotonic()
        try:
            gen = _Counted(gen_factory())
        except ModelLoadError as e:
            failure = str(e)
        if gen is not None:
            if split == "heldout":
                _log_heldout(gen.name, card_id)
            try:
                for suite in suites:
                    scores[suite] = _run_suite(suite, gen, data[suite])
            except Exception as e:  # e.g. CUDA out of memory at long context: leave a record, then fail loudly
                if card_path is not None:
                    hours = (time.monotonic() - start) / 3600
                    record_result(card_path, Result(
                        "failed", {}, None, None, hours, f"{gen.name}: {type(e).__name__}: {e}", None,
                        hardware_profile(),
                    ))
                raise
        gpu_hours = (time.monotonic() - start) / 3600

    if failure is not None:
        report = EvalReport({}, {}, meter.peak_mib, 0.0, gpu_hours, "failed", failure)
        if card_path is not None:
            record_result(card_path, Result("failed", {}, meter.peak_mib, None, gpu_hours, failure, None, hardware_profile()))
        return report
    report = EvalReport(
        scores,
        {s: fmean(v) for s, v in scores.items()},
        meter.peak_mib,
        tokens_per_second(gen.n_tokens, gen.seconds),
        gpu_hours,
        "ok",
    )
    if card_path is not None:
        # Numbers without a verdict: win/tie/loss comes from a paired comparison with the baseline.
        record_result(card_path, Result(
            "measured", {f"{split}/{s}": m for s, m in report.means.items()}, report.peak_vram_mib,
            report.tokens_per_s, gpu_hours, f"{gen.name}; verdict needs a paired comparison", None,
            hardware_profile(),
        ))
    return report


def save_report(report: EvalReport, model: str, split: str, path: Path) -> None:
    """Write the full report, per-item scores included, so two runs can be compared item by item."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "model": model, "split": split, "status": report.status, "notes": report.notes,
        "scores": report.scores, "means": report.means, "peak_vram_mib": report.peak_vram_mib,
        "tokens_per_s": report.tokens_per_s, "gpu_hours": report.gpu_hours,
        "hardware": hardware_profile(),
    }, indent=2))


def _log_heldout(model: str, card_id: str | None) -> None:
    HELDOUT_LOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {"time": datetime.now(timezone.utc).isoformat(), "model": model, "card_id": card_id}
    with HELDOUT_LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")
