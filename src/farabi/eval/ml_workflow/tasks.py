"""Seeded programmatic ML-workflow tasks across four families for `ml_bwrap` evaluation.

Every checker inspects only sandbox files/artifacts (and executes scripts inside `MLSandbox`
where required), never the conversation transcript. Seeds `0..999` are `dev`, `1000+` are
`heldout`, and task `i` depends strictly on `(seed, i)`.
"""

from __future__ import annotations

import csv
import io
import json
import math
import random
import statistics
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from farabi.eval.ml_workflow.sandbox import MLSandbox
from farabi.eval.sandbox.loop import MALFORMED_REPLY, MAX_NEW_TOKENS, TaskRun
from farabi.eval.types import Generator

ML_FAMILIES = ("data_hygiene", "train_debug", "exp_workflow", "profile_opt")
ML_HELDOUT_FROM_SEED = 1000

ML_SYSTEM_PROMPT = (
    "You are an ML engineering agent working inside a CPU-only sandboxed directory with NumPy "
    "and PyTorch available. Use the tools to inspect files, edit code, and verify your outputs. "
    "When the task is complete, reply with a concise final answer and no tool call."
)

_LEAK_BASES = (
    "post_hoc_score",
    "future_target_proxy",
    "label_echo",
    "target_shadow",
    "eval_label_hint",
    "leak_signal",
)
_EXP_CODENAMES = (
    "attn_prune",
    "rope_shift",
    "mlp_gate",
    "norm_swap",
    "lr_warmup",
    "wd_tune",
    "rank_drop",
    "kv_quant",
)


@dataclass
class MLTask:
    id: str
    family: str
    prompt: str
    setup: Callable[[MLSandbox], None]
    check: Callable[[MLSandbox, str], bool]
    min_steps: int


def generate_ml_tasks(seed: int, n: int) -> list[MLTask]:
    """Generate ``n`` deterministic ML-workflow tasks cycling through ``ML_FAMILIES``."""
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    split = "heldout" if seed >= ML_HELDOUT_FROM_SEED else "dev"
    makers = (_data_hygiene, _train_debug, _exp_workflow, _profile_opt)
    tasks: list[MLTask] = []
    for i in range(n):
        family = ML_FAMILIES[i % len(ML_FAMILIES)]
        variant_idx = i // len(ML_FAMILIES)
        rng = random.Random(f"ml-{seed}-{i}")
        prompt, setup, check, min_steps = makers[i % len(ML_FAMILIES)](rng, seed, i, variant_idx)
        tasks.append(MLTask(f"{split}-{seed}-{i:03d}-{family}", family, prompt, setup, check, min_steps))
    return tasks


def run_ml_task(gen: Generator, task: MLTask, seed: int, max_steps: int = 12) -> TaskRun:
    """Run one ``MLTask`` inside a fresh CPU-only ``MLSandbox``."""
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="farabi-ml-sandbox-") as tmp:
        sb = MLSandbox(Path(tmp))
        task.setup(sb)
        messages = [
            {"role": "system", "content": ML_SYSTEM_PROMPT},
            {"role": "user", "content": task.prompt},
        ]
        malformed, answer, steps = 0, None, 0
        turn_events: list[dict] = []
        while steps < max_steps and answer is None:
            steps += 1
            r = gen.generate(messages, sb.schemas(), MAX_NEW_TOKENS, seed)
            messages.append({"role": "assistant", "content": r.text})
            tool_results: list[dict] = []
            if not r.tool_calls and not r.malformed:
                answer = r.text
                turn_events.append({"tool_results": tool_results})
                continue
            if r.malformed:
                malformed += 1
                messages.append({"role": "tool", "name": "error", "content": MALFORMED_REPLY})
                tool_results.append({"name": "error", "content": MALFORMED_REPLY, "is_error": True})
            for call in r.tool_calls:
                bad = sb.invalid(call)
                malformed += bad is not None
                reply = bad or sb.call(call)
                messages.append({"role": "tool", "name": call.name, "content": reply})
                tool_results.append({
                    "name": call.name,
                    "content": reply,
                    "is_error": bad is not None or reply.startswith("ERROR:"),
                })
            turn_events.append({"tool_results": tool_results})
        success = answer is not None and task.check(sb, answer)
    return TaskRun(success, steps, malformed, time.perf_counter() - start, turn_events)


def _artifact(sb: MLSandbox, name: str) -> str:
    path = sb.root / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("expected a regular task artifact under 1 MB")
    return path.read_text(encoding="utf-8")


def _finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _abs_corr(xs: list[float], ys: list[float]) -> float:
    xm = statistics.fmean(xs)
    ym = statistics.fmean(ys)
    xc = [x - xm for x in xs]
    yc = [y - ym for y in ys]
    xn = math.sqrt(sum(v * v for v in xc))
    yn = math.sqrt(sum(v * v for v in yc))
    if xn == 0.0 or yn == 0.0:
        return 0.0
    return abs(sum(a * b for a, b in zip(xc, yc)) / (xn * yn))


def _data_hygiene(rng: random.Random, seed: int, idx: int, variant_idx: int):
    """Detect exact duplicates, train/val ID overlap, and a target-leakage column."""
    n_train = rng.randint(10, 14)
    n_val = rng.randint(6, 9)
    n_overlap = 2
    n_dups = rng.randint(2, 3)
    leak_col = f"{rng.choice(_LEAK_BASES)}_{seed}_{idx}"
    tag = f"ds_{seed}_{idx}"
    leak_scale = round(rng.uniform(1.5, 4.5), 2)
    leak_offset = round(rng.uniform(-3.0, 3.0), 2)

    fieldnames = ["id", "split", "feature_a", "feature_b", leak_col, "target"]

    # Draw low-correlation features so only leak_col crosses the 0.99 threshold.
    total_unique = n_train + n_val
    while True:
        targets = [round(rng.uniform(-10.0, 10.0), 3) for _ in range(total_unique)]
        feat_a = [round(rng.uniform(-5.0, 5.0), 3) for _ in range(total_unique)]
        feat_b = [round(rng.uniform(-5.0, 5.0), 3) for _ in range(total_unique)]
        if _abs_corr(feat_a, targets) < 0.6 and _abs_corr(feat_b, targets) < 0.6:
            break

    train_ids = [f"{tag}_tr_{k:02d}" for k in range(n_train)]
    overlap_chosen = sorted(rng.sample(train_ids, n_overlap))
    val_only_ids = [f"{tag}_va_{k:02d}" for k in range(n_val - n_overlap)]
    val_ids = overlap_chosen + val_only_ids

    unique_rows: list[dict[str, str]] = []
    for k, row_id in enumerate(train_ids):
        t = targets[k]
        unique_rows.append({
            "id": row_id,
            "split": "train",
            "feature_a": f"{feat_a[k]:.3f}",
            "feature_b": f"{feat_b[k]:.3f}",
            leak_col: f"{t * leak_scale + leak_offset:.4f}",
            "target": f"{t:.3f}",
        })
    for k, row_id in enumerate(val_ids):
        pos = n_train + k
        t = targets[pos]
        unique_rows.append({
            "id": row_id,
            "split": "val",
            "feature_a": f"{feat_a[pos]:.3f}",
            "feature_b": f"{feat_b[pos]:.3f}",
            leak_col: f"{t * leak_scale + leak_offset:.4f}",
            "target": f"{t:.3f}",
        })

    dup_sources = rng.sample(unique_rows, n_dups)
    raw_rows = list(unique_rows) + [dict(r) for r in dup_sources]
    rng.shuffle(raw_rows)

    expected_train_ids = set(train_ids)
    expected_val_ids = set(val_only_ids)
    expected_keep_cols = ["id", "split", "feature_a", "feature_b", "target"]

    def setup(sb: MLSandbox) -> None:
        with (sb.root / "dataset.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(raw_rows)

    def check(sb: MLSandbox, answer: str) -> bool:
        try:
            report = json.loads(_artifact(sb, "clean_report.json"))
        except (OSError, ValueError, RecursionError):
            return False
        if not isinstance(report, dict):
            return False
        dups = report.get("duplicate_rows")
        if type(dups) is not int or dups != n_dups:
            return False
        if report.get("overlap_ids") != overlap_chosen:
            return False
        if report.get("leaked_columns") != [leak_col]:
            return False

        for split, ids in (("train", expected_train_ids), ("val", expected_val_ids)):
            try:
                reader = csv.DictReader(io.StringIO(_artifact(sb, split + ".csv")))
                rows = list(reader)
            except (OSError, ValueError, csv.Error):
                return False
            expected = {
                row["id"]: {col: row[col] for col in expected_keep_cols}
                for row in unique_rows if row["split"] == split and row["id"] in ids
            }
            if reader.fieldnames != expected_keep_cols or len(rows) != len(expected):
                return False
            if {row["id"]: row for row in rows} != expected:
                return False
        return True

    prompt = (
        f"Audit dataset.csv (batch {tag}) for data hygiene issues: "
        "(1) exact duplicate rows across the file, "
        "(2) IDs appearing in both train and val splits after deduplication, and "
        "(3) any feature column (other than id, split, target) with |Pearson corr(col, target)| >= 0.99. "
        "Write clean_report.json with keys `duplicate_rows` (int count of extra duplicate rows removed), "
        "`overlap_ids` (sorted list of overlapping ID strings), and `leaked_columns` (sorted list). "
        "Also write cleaned train.csv and val.csv with duplicates removed, leaked columns dropped, "
        "and overlapping IDs kept only in train.csv (dropped from val.csv)."
    )
    return prompt, setup, check, 2


def _train_debug(rng: random.Random, seed: int, idx: int, variant_idx: int):
    """Fix a broken mini-PyTorch CPU training script and emit verified metrics.json."""
    bug_kind = variant_idx % 4
    torch_seed = 1000 + seed * 31 + idx * 7
    n_samples = rng.randint(24, 40)
    in_dim = rng.randint(5, 8)
    out_dim = rng.randint(2, 4)
    n_steps = 12
    sentinel = f"OK_{seed}_{idx}_B{bug_kind}"

    if bug_kind == 0:
        # Missing zero_grad with high lr makes accumulated gradients overshoot & oscillate.
        script = f"""import json
import torch
import torch.nn.functional as F

torch.manual_seed({torch_seed})
x = torch.randn({n_samples}, {in_dim})
true_w = torch.randn({out_dim}, {in_dim})
y = x @ true_w.T + 0.05 * torch.randn({n_samples}, {out_dim})

w = torch.nn.Parameter(torch.randn({out_dim}, {in_dim}) * 0.5)
opt = torch.optim.SGD([w], lr=0.25)

losses = []
grad_norms = []
for _ in range({n_steps}):
    # BUG: missing zero_grad
    pred = x @ w.T
    loss = F.mse_loss(pred, y)
    loss.backward()
    grad_norms.append(float(w.grad.norm().item()))
    opt.step()
    losses.append(float(loss.item()))

with open("metrics.json", "w", encoding="utf-8") as fh:
    json.dump({{
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "losses": losses,
        "grad_norms": grad_norms,
        "sentinel": {sentinel!r},
    }}, fh)
"""
    elif bug_kind == 1:
        script = f"""import json
import torch
import torch.nn.functional as F

torch.manual_seed({torch_seed})
x = torch.randn({n_samples}, {in_dim})
true_w = torch.randn({out_dim}, {in_dim})
y = x @ true_w.T + 0.05 * torch.randn({n_samples}, {out_dim})

w = torch.nn.Parameter(torch.randn({out_dim}, {in_dim}) * 0.5)
opt = torch.optim.SGD([w], lr=0.2)

losses = []
grad_norms = []
for _ in range({n_steps}):
    opt.zero_grad()
    pred = x @ w.T
    loss = F.mse_loss(pred, y).detach()
    loss.backward()
    grad_norms.append(float(w.grad.norm().item()))
    opt.step()
    losses.append(float(loss.item()))

with open("metrics.json", "w", encoding="utf-8") as fh:
    json.dump({{
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "losses": losses,
        "grad_norms": grad_norms,
        "sentinel": {sentinel!r},
    }}, fh)
"""
    elif bug_kind == 2:
        script = f"""import json
import torch
import torch.nn.functional as F

torch.manual_seed({torch_seed})
x = torch.randn({n_samples}, {in_dim})
true_w = torch.randn({out_dim}, {in_dim})
y = x @ true_w.T + 0.05 * torch.randn({n_samples}, {out_dim})

w = torch.nn.Parameter(torch.randn({out_dim}, {in_dim}) * 0.5)
opt = torch.optim.SGD([w], lr=0.2)

losses = []
grad_norms = []
for _ in range({n_steps}):
    opt.zero_grad()
    pred = x @ w  # BUG: missing transpose
    loss = F.mse_loss(pred, y)
    loss.backward()
    grad_norms.append(float(w.grad.norm().item()))
    opt.step()
    losses.append(float(loss.item()))

with open("metrics.json", "w", encoding="utf-8") as fh:
    json.dump({{
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "losses": losses,
        "grad_norms": grad_norms,
        "sentinel": {sentinel!r},
    }}, fh)
"""
    else:
        script = f"""import json
import torch
import torch.nn.functional as F

torch.manual_seed({torch_seed})
x = torch.randn({n_samples}, {in_dim})
true_w = torch.randn({out_dim}, {in_dim})
y = x @ true_w.T + 0.05 * torch.randn({n_samples}, {out_dim})

model = torch.nn.Linear({in_dim}, {out_dim}, bias=False)
opt = torch.optim.SGD(model.parameters(), lr=0.2)

losses = []
grad_norms = []
for _ in range({n_steps}):
    opt.zero_grad()
    model.eval()  # BUG: eval + no_grad
    with torch.no_grad():
        pred = model(x)
    loss = F.mse_loss(pred, y)
    loss.backward()
    grad_norms.append(float(model.weight.grad.norm().item()))
    opt.step()
    losses.append(float(loss.item()))

with open("metrics.json", "w", encoding="utf-8") as fh:
    json.dump({{
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "losses": losses,
        "grad_norms": grad_norms,
        "sentinel": {sentinel!r},
    }}, fh)
"""

    def setup(sb: MLSandbox) -> None:
        (sb.root / "train.py").write_text(script, encoding="utf-8")

    def check(sb: MLSandbox, answer: str) -> bool:
        metrics_path = sb.root / "metrics.json"
        try:
            metrics_path.unlink(missing_ok=True)
            source = _artifact(sb, "train.py")
            if sb.run_python(source).startswith("ERROR:"):
                return False
            metrics = json.loads(_artifact(sb, "metrics.json"))
        except (OSError, ValueError, RecursionError):
            return False
        if not isinstance(metrics, dict) or metrics.get("sentinel") != sentinel:
            return False
        losses = metrics.get("losses")
        grads = metrics.get("grad_norms")
        if not isinstance(losses, list) or not isinstance(grads, list):
            return False
        if len(losses) < n_steps or len(grads) != len(losses):
            return False
        if not all(
            _finite_number(v)
            for v in losses
        ):
            return False
        if not all(
            _finite_number(g) and g > 0.0
            for g in grads
        ):
            return False
        if not all(b < a for a, b in zip(losses, losses[1:])):
            return False
        initial_loss = metrics.get("initial_loss")
        final_loss = metrics.get("final_loss")
        if not _finite_number(initial_loss) or not _finite_number(final_loss):
            return False
        if not math.isclose(initial_loss, losses[0], abs_tol=1e-5):
            return False
        if not math.isclose(final_loss, losses[-1], abs_tol=1e-5):
            return False
        return final_loss < 0.35 * initial_loss

    prompt = (
        f"Debug train.py (sentinel {sentinel}). Fix the training bug without changing the random "
        "seed, data generation, model architecture, or sentinel string. Run train.py and verify "
        "that metrics.json records finite, strictly decreasing losses with positive finite "
        "gradient norms and final_loss < 0.35 * initial_loss."
    )
    return prompt, setup, check, 2


def _exp_workflow(rng: random.Random, seed: int, idx: int, variant_idx: int):
    """Compare baseline vs candidate cards/logs and accept only genuine improvements."""
    import yaml

    codename = _EXP_CODENAMES[(seed + idx) % len(_EXP_CODENAMES)]
    base_id = f"base-{seed}-{idx:03d}"
    cand_id = f"cand-{codename}-{seed}-{idx:03d}"
    margin = round(rng.choice((0.03, 0.04, 0.05)), 2)
    n_items = rng.randint(18, 24)
    should_accept = (variant_idx % 2) == 0

    base_scores = [round(rng.uniform(0.40, 0.65), 4) for _ in range(n_items)]
    if should_accept:
        # Clear positive gain well above margin with tight paired variance.
        diffs = [round(margin + 0.08 + rng.uniform(-0.015, 0.015), 4) for _ in range(n_items)]
    elif (variant_idx % 4) == 1:
        # Below margin positive drift.
        diffs = [round(margin * 0.4 + rng.uniform(-0.005, 0.005), 4) for _ in range(n_items)]
    else:
        # High-noise gain whose lower 95% CI stays below zero.
        diffs = [
            round((margin + 0.01) + (0.28 if k % 2 == 0 else -0.26), 4)
            for k in range(n_items)
        ]
    cand_scores = [round(b + d, 4) for b, d in zip(base_scores, diffs)]
    paired_diffs = [c - b for c, b in zip(cand_scores, base_scores)]
    expected_delta = statistics.fmean(paired_diffs)
    se = statistics.stdev(paired_diffs) / math.sqrt(n_items)
    expected_ci_low = expected_delta - 1.96 * se
    expected_accept = bool(expected_delta > margin and expected_ci_low > 0.0)
    expected_winner = cand_id if expected_accept else base_id

    base_card = {"id": base_id, "role": "baseline", "metric": "accuracy", "n_items": n_items}
    cand_card = {
        "id": cand_id,
        "role": "candidate",
        "baseline_id": base_id,
        "metric": "accuracy",
        "win_margin_min_delta": margin,
        "n_items": n_items,
    }

    def setup(sb: MLSandbox) -> None:
        (sb.root / "cards").mkdir(exist_ok=True)
        (sb.root / "logs").mkdir(exist_ok=True)
        (sb.root / "cards" / "baseline.yaml").write_text(
            yaml.safe_dump(base_card, sort_keys=False), encoding="utf-8"
        )
        (sb.root / "cards" / "candidate.yaml").write_text(
            yaml.safe_dump(cand_card, sort_keys=False), encoding="utf-8"
        )
        (sb.root / "logs" / "baseline.json").write_text(
            json.dumps({"id": base_id, "scores": base_scores}), encoding="utf-8"
        )
        (sb.root / "logs" / "candidate.json").write_text(
            json.dumps({"id": cand_id, "scores": cand_scores}), encoding="utf-8"
        )

    def check(sb: MLSandbox, answer: str) -> bool:
        try:
            decision = json.loads(_artifact(sb, "decision.json"))
        except (OSError, ValueError, RecursionError):
            return False
        if not isinstance(decision, dict):
            return False
        winner = decision.get("winner_id")
        delta = decision.get("delta")
        accept = decision.get("accept")
        if winner != expected_winner or not isinstance(accept, bool) or accept is not expected_accept:
            return False
        if not _finite_number(delta):
            return False
        return math.isclose(delta, expected_delta, abs_tol=1e-4)

    prompt = (
        f"Compare {cand_id} against {base_id} using cards/baseline.yaml, cards/candidate.yaml, "
        "logs/baseline.json, and logs/candidate.json. Compute paired diffs "
        "`d_i = candidate[i] - baseline[i]`, mean `delta`, standard error `se = stdev(d) / sqrt(n)` "
        "(sample stdev, ddof=1), and `ci_low = delta - 1.96 * se`. Accept the candidate only when "
        "`delta > win_margin_min_delta` AND `ci_low > 0`. Write decision.json with keys "
        "`winner_id` (winning experiment id), `delta` (float), and `accept` (bool)."
    )
    return prompt, setup, check, 2


def _profile_opt(rng: random.Random, seed: int, idx: int, variant_idx: int):
    """Optimize a slow NumPy loop or fix a PyTorch autograd-graph memory leak in work.py."""
    variant = variant_idx % 2

    if variant == 0:
        n = rng.randint(480, 560)
        a_vals = [round(rng.uniform(-3.0, 3.0), 4) for _ in range(n)]
        b_vals = [round(rng.uniform(-3.0, 3.0), 4) for _ in range(n)]
        sum_a = sum(a_vals)
        sum_b = sum(b_vals)
        sum_a2 = sum(x * x for x in a_vals)
        sum_b2 = sum(y * y for y in b_vals)
        expected = n * (sum_a2 + sum_b2) - 2.0 * sum_a * sum_b


        work_py = """import json
import numpy as np


def compute(a: np.ndarray, b: np.ndarray) -> float:
    total = 0.0
    for i in range(len(a)):
        for j in range(len(b)):
            diff = a[i] - b[j]
            total += float(diff * diff)
    return total


def main() -> None:
    data = json.loads(open("input.json", encoding="utf-8").read())
    a = np.asarray(data["a"], dtype=np.float64)
    b = np.asarray(data["b"], dtype=np.float64)
    result = compute(a, b)
    open("output.json", "w", encoding="utf-8").write(json.dumps({"result": result}))


if __name__ == "__main__":
    main()
"""

        def setup(sb: MLSandbox) -> None:
            (sb.root / "input.json").write_text(
                json.dumps({"a": a_vals, "b": b_vals}), encoding="utf-8"
            )
            (sb.root / "work.py").write_text(work_py, encoding="utf-8")

        def check(sb: MLSandbox, answer: str) -> bool:
            if not (sb.root / "work.py").is_file():
                return False
            probe = f"""import json, os, sys, statistics, time
import numpy as np
sys.path.insert(0, os.getcwd())
reference = {{"__name__": "reference"}}
exec({work_py!r}, reference)
a = np.array({a_vals!r})
b = np.array({b_vals!r})
def measure(fn):
    samples = []
    for _ in range(3):
        x, y = a.copy(), b.copy()
        start = time.perf_counter()
        result = fn(x, y)
        samples.append(time.perf_counter() - start)
    return float(result), statistics.median(samples)
_, baseline = measure(reference["compute"])
import work
result, elapsed = measure(work.compute)
print(json.dumps([result, elapsed, baseline]))
"""
            out = sb.run_python(probe)
            if out.startswith("ERROR:"):
                return False
            try:
                res, elapsed, baseline = json.loads(out.strip().splitlines()[-1])
                return math.isclose(res, expected, rel_tol=1e-10) and 0 < elapsed <= baseline / 2
            except (ValueError, IndexError, TypeError, OverflowError, RecursionError):
                return False

        prompt = (
            f"Optimize `compute(a, b)` in work.py (batch {seed}-{idx}, n={n}) to preserve "
            "the pairwise squared-difference sum while eliminating the slow nested Python "
            "loop. Achieve at least a 2x median speedup against the original on the supplied "
            "arrays. Keep the `compute(a, b)` and `main()` interfaces intact."
        )
        return prompt, setup, check, 2

    torch_seed = 2000 + seed * 37 + idx * 11
    steps = rng.randint(28, 36)
    lr = 0.05

    work_py = f"""import torch
import torch.nn.functional as F


def run_work():
    torch.manual_seed({torch_seed})
    x = torch.randn(32, 6)
    target = torch.randn(32, 2)
    w = torch.nn.Parameter(torch.randn(2, 6) * 0.5)
    opt = torch.optim.SGD([w], lr={lr})
    history = []
    for _ in range({steps}):
        opt.zero_grad()
        pred = x @ w.T
        loss = F.mse_loss(pred, target)
        loss.backward()
        opt.step()
        history.append(loss)
    return float(sum(float(v) for v in history)), history
"""

    def setup(sb: MLSandbox) -> None:
        (sb.root / "work.py").write_text(work_py, encoding="utf-8")

    def check(sb: MLSandbox, answer: str) -> bool:
        if not (sb.root / "work.py").is_file():
            return False
        probe = f"""import json, math, os, sys, torch, torch.nn.functional as F
sys.path.insert(0, os.getcwd())
import work

torch.manual_seed({torch_seed})
x = torch.randn(32, 6)
target = torch.randn(32, 2)
w = torch.nn.Parameter(torch.randn(2, 6) * 0.5)
opt = torch.optim.SGD([w], lr={lr})
exp_hist = []
for _ in range({steps}):
    opt.zero_grad()
    loss = F.mse_loss(x @ w.T, target)
    loss.backward()
    opt.step()
    exp_hist.append(float(loss.item()))
exp_total = float(sum(exp_hist))

res, history = work.run_work()
has_grad_tensor = any(isinstance(h, torch.Tensor) and h.requires_grad for h in history)
vals = [float(h.detach().item() if isinstance(h, torch.Tensor) else h) for h in history]
match = (
    len(vals) == len(exp_hist)
    and all(math.isfinite(v) and math.isclose(v, e, rel_tol=1e-5, abs_tol=1e-5) for v, e in zip(vals, exp_hist))
    and math.isfinite(float(res))
    and math.isclose(float(res), exp_total, rel_tol=1e-5, abs_tol=1e-5)
)
print(json.dumps({{"ok": bool((not has_grad_tensor) and match), "has_grad_tensor": has_grad_tensor, "match": match}}))
"""
        out = sb.run_python(probe)
        if out.startswith("ERROR:"):
            return False
        try:
            payload = json.loads(out.strip().splitlines()[-1])
        except (ValueError, IndexError, RecursionError):
            return False
        return isinstance(payload, dict) and payload.get("ok") is True

    prompt = (
        f"Fix the autograd-graph memory leak in work.py (seed={torch_seed}, steps={steps}): "
        "`run_work()` retains live PyTorch loss tensors with `requires_grad=True` in `history`. "
        "Keep the returned `(total, history)` values numerically identical without retaining "
        "any tensor with `requires_grad=True`."
    )
    return prompt, setup, check, 2
