"""Paired bootstrap and win/tie/loss verdicts."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

_CHUNK = 1_000  # bootstrap rows per batch, so memory stays small for large suites


@dataclass(frozen=True)
class BootResult:
    mean_diff: float  # mean of b - a
    lo: float  # 2.5th percentile of the bootstrap mean differences
    hi: float  # 97.5th percentile


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_boot: int = 10_000, seed: int = 0
) -> BootResult:
    """95% percentile interval on mean(b - a), resampling item indices shared by both arms."""
    if len(a) != len(b):
        raise ValueError(f"paired arms differ in length: {len(a)} vs {len(b)}")
    if len(a) == 0:
        raise ValueError("paired_bootstrap needs at least one item")
    left, right = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if left.ndim != 1 or right.ndim != 1:
        raise ValueError("expected one scalar per item")
    d = right - left
    if not np.isfinite(d).all() or n_boot < 1:
        raise ValueError("need finite differences and positive n_boot")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for start in range(0, n_boot, _CHUNK):
        rows = min(_CHUNK, n_boot - start)
        idx = rng.integers(0, len(d), size=(rows, len(d)))
        means[start:start + rows] = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return BootResult(mean_diff=float(d.mean()), lo=float(lo), hi=float(hi))


def verdict(r: BootResult) -> Literal["win", "tie", "loss"]:
    if not np.isfinite([r.mean_diff, r.lo, r.hi]).all() or r.lo > r.hi:
        raise ValueError("invalid bootstrap interval")
    if r.lo > 0:
        return "win"
    if r.hi < 0:
        return "loss"
    return "tie"


def reasoning_guard(donor: float, model: float) -> bool:
    """Compare fractional EvalReport means with a two-percentage-point margin."""
    if not (0 <= donor <= 1 and 0 <= model <= 1):
        raise ValueError("expected fractions in [0, 1], use reasoning_guard_pct for percentages")
    return reasoning_guard_pct(100 * donor, 100 * model)


def reasoning_guard_pct(donor_pct: float, model_pct: float) -> bool:
    """True when the model is not materially worse than the donor (drop of at most 2 points)."""
    if not (0 <= donor_pct <= 100 and 0 <= model_pct <= 100):
        raise ValueError("expected percentages in [0, 100]")
    # The tolerance absorbs float error: 32.2 - 30.2 is 2.0000000000000036.
    return donor_pct - model_pct <= 2.0 + 1e-9
