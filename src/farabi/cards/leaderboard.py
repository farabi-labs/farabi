"""LEADERBOARD.md, generated from experiments/<id>/card.yaml. Never hand-edited."""

from pathlib import Path

from farabi.cards.schema import ExperimentCard, load_card

TRACK_ORDER = ["farabi-0", "explore"]
STATUS_ORDER = ["win", "tie", "loss", "measured", "failed", "pending"]
HEADER = "| id | axis | rung | status | metric | scores | peak VRAM MiB | tok/s | GPU h |"
RULE = "|---|---|---|---|---|---|---|---|---|"


def _num(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"


def _row(card: ExperimentCard) -> str:
    r = card.result
    if r is None:
        return f"| {card.id} | {card.axis} | {card.rung} | pending | {card.metric} | - | - | - | - |"
    status = r.status
    if status == "win" and not (r.verified_by or "").strip():
        status = "win (unverified)"
    scores = ", ".join(f"{k}={v:g}" for k, v in sorted(r.scores.items())) or "-"
    return (
        f"| {card.id} | {card.axis} | {card.rung} | {status} | {card.metric} | {scores} "
        f"| {_num(r.peak_vram_mib)} | {_num(r.tokens_per_s)} | {_num(r.gpu_hours)} |"
    )


def _status(card: ExperimentCard) -> str:
    return "pending" if card.result is None else card.result.status


def build_leaderboard(experiments_dir: Path) -> str:
    cards = [load_card(p) for p in sorted(Path(experiments_dir).glob("*/card.yaml"))]
    lines = ["# Leaderboard", "", "Generated from `experiments/*/card.yaml`. Do not edit by hand.", ""]
    for c in cards:
        if c.track not in TRACK_ORDER or _status(c) not in STATUS_ORDER:
            raise ValueError(f"{c.id}: unknown track {c.track!r} or status {_status(c)!r}")
    if not cards:
        lines.append("No experiments yet.")
        return "\n".join(lines) + "\n"
    for track in TRACK_ORDER:
        group = [c for c in cards if c.track == track]
        if not group:
            continue
        group.sort(key=lambda c: (STATUS_ORDER.index(_status(c)), c.id))
        lines += [f"## {track}", "", HEADER, RULE, *map(_row, group), ""]
    return "\n".join(lines)
