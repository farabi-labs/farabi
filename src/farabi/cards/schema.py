"""Experiment cards: written before an experiment runs, result appended after."""

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal, get_args

import math

import yaml

Track = Literal["farabi-0", "explore"]
Axis = Literal["A", "B", "C", "D", "baseline"]
Rung = Literal["probe", "block-local", "adapter", "micro", "measure"]
# "measured" is a run with numbers but no verdict yet: a baseline, or a single run not yet compared.
Status = Literal["win", "tie", "loss", "measured", "failed"]

MAX_GPU_HOURS = 6.0


class CardNotPreRegistered(Exception):
    """A result was recorded on a card whose hypothesis, metric or win margin is empty."""


@dataclass
class Result:
    status: Status
    scores: dict[str, float]
    peak_vram_mib: float | None
    tokens_per_s: float | None
    gpu_hours: float
    notes: str
    verified_by: str | None
    hardware: dict | None = None  # farabi.gpu.profile.hardware_profile() of the machine that ran it


@dataclass
class ExperimentCard:
    id: str
    track: Track
    axis: Axis
    rung: Rung
    hypothesis: str
    change: str
    metric: str
    win_margin: str
    gpu_budget_hours: float
    baseline_id: str | None
    result: Result | None


def _check_keys(data: dict, cls: type, where: Path) -> None:
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    missing = sorted(known - set(data))
    if unknown or missing:
        raise ValueError(
            f"{where}: {cls.__name__} has unknown keys {unknown} and missing keys {missing}"
        )


def load_card(path: Path) -> ExperimentCard:
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: card file is not a mapping")
    # A card written before its run may leave these out.
    data.setdefault("baseline_id", None)
    data.setdefault("result", None)
    _check_keys(data, ExperimentCard, path)
    result = data["result"]
    if result is not None:
        result.setdefault("hardware", None)
        _check_keys(result, Result, path)
        data["result"] = Result(**result)
    return ExperimentCard(**data)


def save_card(card: ExperimentCard, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(asdict(card), sort_keys=False))


def validate(card: ExperimentCard) -> list[str]:
    errors = []
    if not card.id:
        errors.append("id is empty")
    for name, allowed in (("track", Track), ("axis", Axis), ("rung", Rung)):
        value = getattr(card, name)
        if value not in get_args(allowed):
            errors.append(f"{name} {value!r} is not one of {get_args(allowed)}")
    if not math.isfinite(card.gpu_budget_hours) or card.gpu_budget_hours <= 0:
        errors.append(f"gpu_budget_hours {card.gpu_budget_hours} must be positive")
    if card.gpu_budget_hours > MAX_GPU_HOURS:
        errors.append(
            f"gpu_budget_hours {card.gpu_budget_hours} exceeds 6 h; needs owner approval"
        )
    if card.result is not None and card.result.status not in get_args(Status):
        errors.append(f"result.status {card.result.status!r} is not one of {get_args(Status)}")
    return errors


def require_registration(card: ExperimentCard) -> None:
    empty = [n for n in ("hypothesis", "metric", "win_margin") if not (getattr(card, n) or "").strip()]
    if empty:
        raise CardNotPreRegistered(f"{card.id}: empty {', '.join(empty)}; fill them before running")


def record_result(path: Path, result: Result) -> None:
    card = load_card(path)
    require_registration(card)
    if not all(math.isfinite(v) for v in result.scores.values()):
        raise ValueError("non-finite score")
    card.result = result
    save_card(card, path)
