"""Tests for the seeded `ml_workflow` benchmark suite and `eval/run.py` wiring."""

from __future__ import annotations

import csv
import json
import math
import statistics
import tempfile
from pathlib import Path

import pytest

from farabi.eval import run as run_mod
from farabi.eval.ml_workflow import (
    ML_FAMILIES,
    ML_HELDOUT_FROM_SEED,
    ML_SANDBOX_PROFILE,
    MLSandbox,
    generate_ml_tasks,
)
from farabi.eval.run import run_eval
from farabi.models.fake import FakeGenerator


def _solve_reference(task, sb: MLSandbox) -> str:
    """Deterministic reference solver per task family used to verify checkers."""
    if task.family == "data_hygiene":
        with (sb.root / "dataset.csv").open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            fieldnames = list(reader.fieldnames or [])
            raw_rows = list(reader)

        seen_rows: set[tuple[str, ...]] = set()
        unique_rows: list[dict[str, str]] = []
        dup_count = 0
        for row in raw_rows:
            key = tuple(row[col] for col in fieldnames)
            if key in seen_rows:
                dup_count += 1
            else:
                seen_rows.add(key)
                unique_rows.append(row)

        train_ids = {r["id"] for r in unique_rows if r["split"] == "train"}
        val_ids = {r["id"] for r in unique_rows if r["split"] == "val"}
        overlap_ids = sorted(train_ids & val_ids)

        feature_cols = [c for c in fieldnames if c not in ("id", "split", "target")]
        targets = [float(r["target"]) for r in unique_rows]
        t_mean = statistics.fmean(targets)
        t_centered = [t - t_mean for t in targets]
        t_norm = math.sqrt(sum(v * v for v in t_centered))

        leaked_cols: list[str] = []
        for col in feature_cols:
            vals = [float(r[col]) for r in unique_rows]
            v_mean = statistics.fmean(vals)
            v_centered = [v - v_mean for v in vals]
            v_norm = math.sqrt(sum(v * v for v in v_centered))
            if v_norm > 0 and t_norm > 0:
                corr = abs(sum(a * b for a, b in zip(v_centered, t_centered)) / (v_norm * t_norm))
                if corr >= 0.99:
                    leaked_cols.append(col)
        leaked_cols.sort()

        keep_cols = [c for c in fieldnames if c not in leaked_cols]
        train_rows = [r for r in unique_rows if r["split"] == "train"]
        val_rows = [r for r in unique_rows if r["split"] == "val" and r["id"] not in train_ids]

        for fname, rows in (("train.csv", train_rows), ("val.csv", val_rows)):
            with (sb.root / fname).open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=keep_cols)
                writer.writeheader()
                for row in rows:
                    writer.writerow({c: row[c] for c in keep_cols})

        report = {
            "duplicate_rows": dup_count,
            "overlap_ids": overlap_ids,
            "leaked_columns": leaked_cols,
        }
        (sb.root / "clean_report.json").write_text(json.dumps(report), encoding="utf-8")
        return "cleaned dataset.csv"

    if task.family == "train_debug":
        src = (sb.root / "train.py").read_text(encoding="utf-8")
        src = src.replace("# BUG: missing zero_grad\n", "opt.zero_grad()\n")
        src = src.replace("loss = F.mse_loss(pred, y).detach()", "loss = F.mse_loss(pred, y)")
        src = src.replace("pred = x @ w  # BUG: missing transpose", "pred = x @ w.T")
        src = src.replace(
            "model.eval()  # BUG: eval + no_grad\n    with torch.no_grad():\n        pred = model(x)",
            "model.train()\n    pred = model(x)",
        )
        (sb.root / "train.py").write_text(src, encoding="utf-8")
        out = sb.run_python(src)
        assert not out.startswith("ERROR:"), f"reference train.py failed: {out}"
        return "fixed train.py"

    if task.family == "exp_workflow":
        import yaml

        base_card = yaml.safe_load((sb.root / "cards" / "baseline.yaml").read_text(encoding="utf-8"))
        cand_card = yaml.safe_load((sb.root / "cards" / "candidate.yaml").read_text(encoding="utf-8"))
        base_scores = json.loads((sb.root / "logs" / "baseline.json").read_text(encoding="utf-8"))["scores"]
        cand_scores = json.loads((sb.root / "logs" / "candidate.json").read_text(encoding="utf-8"))["scores"]

        diffs = [c - b for c, b in zip(cand_scores, base_scores)]
        delta = statistics.fmean(diffs)
        sd = statistics.stdev(diffs)
        se = sd / math.sqrt(len(diffs))
        ci_low = delta - 1.96 * se
        margin = float(cand_card["win_margin_min_delta"])
        accept = bool(delta > margin and ci_low > 0.0)
        winner_id = cand_card["id"] if accept else base_card["id"]
        decision = {"winner_id": winner_id, "delta": round(delta, 6), "accept": accept}
        (sb.root / "decision.json").write_text(json.dumps(decision), encoding="utf-8")
        return json.dumps(decision)

    if task.family == "profile_opt":
        src = (sb.root / "work.py").read_text(encoding="utf-8")
        if "def run_work():" in src and "history = []" in src:
            # Remove retained computation graphs in history list
            src = src.replace("history.append(loss)", "history.append(loss.item())")
            (sb.root / "work.py").write_text(src, encoding="utf-8")
        else:
            # Vectorize quadratic nested loop over NumPy array
            fast = """import json
import numpy as np


def compute(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum((a[:, None] - b[None, :]) ** 2))


def main() -> None:
    data = json.loads(open("input.json", encoding="utf-8").read())
    a = np.asarray(data["a"], dtype=np.float64)
    b = np.asarray(data["b"], dtype=np.float64)
    result = compute(a, b)
    open("output.json", "w", encoding="utf-8").write(json.dumps({"result": result}))


if __name__ == "__main__":
    main()
"""
            (sb.root / "work.py").write_text(fast, encoding="utf-8")
        return "optimized work.py"

    raise AssertionError(f"unknown family {task.family!r}")


def test_generate_ml_tasks_dev_and_heldout_disjoint() -> None:
    dev = generate_ml_tasks(0, 12)
    heldout = generate_ml_tasks(ML_HELDOUT_FROM_SEED, 12)

    assert len(dev) == 12
    assert len(heldout) == 12
    assert {t.family for t in dev} == set(ML_FAMILIES)
    assert {t.family for t in heldout} == set(ML_FAMILIES)
    assert {t.id for t in dev}.isdisjoint({t.id for t in heldout})
    assert {t.prompt for t in dev}.isdisjoint({t.prompt for t in heldout})
    assert all(t.id.startswith("dev-0-") for t in dev)
    assert all(t.id.startswith(f"heldout-{ML_HELDOUT_FROM_SEED}-") for t in heldout)
    assert all(t.min_steps >= 2 for t in dev + heldout)

    # Prefix stability: longer list starts with identical shorter list.
    assert [t.id for t in generate_ml_tasks(0, 4)] == [t.id for t in dev[:4]]
    assert [t.prompt for t in generate_ml_tasks(0, 4)] == [t.prompt for t in dev[:4]]


def test_each_ml_family_reference_solution_passes_and_noop_fails() -> None:
    # 16 dev tasks cover all 4 families x 4 variants (all 4 train_debug bugs,
    # accept / below-margin / high-noise exp_workflow branches, and both profile_opt variants).
    tasks = generate_ml_tasks(0, 16) + generate_ml_tasks(ML_HELDOUT_FROM_SEED, 4)
    for task in tasks:
        with tempfile.TemporaryDirectory(prefix="farabi-ml-test-") as tmp:
            sb = MLSandbox(Path(tmp))
            task.setup(sb)
            assert task.check(sb, "no-op answer") is False, f"no-op passed for {task.id}"

        with tempfile.TemporaryDirectory(prefix="farabi-ml-ref-") as tmp:
            sb = MLSandbox(Path(tmp))
            task.setup(sb)
            answer = _solve_reference(task, sb)
            assert task.check(sb, answer) is True, f"reference solution failed for {task.id}"


def test_eval_run_supports_ml_workflow_suite_and_records_ml_bwrap_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_mod, "LOCK_PATH", tmp_path / "gpu.lock")
    monkeypatch.chdir(tmp_path)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "ml_workflow.json").write_text(
        json.dumps({"n_tasks": 4, "seeds": [0]}), encoding="utf-8"
    )
    (data_dir / "sandbox.json").write_text(
        json.dumps({"n_tasks": 1, "seeds": [0]}), encoding="utf-8"
    )

    report = run_eval(
        lambda: FakeGenerator(["giving up"] * 4),
        ["ml_workflow"],
        "dev",
        False,
        None,
        data_dir,
    )
    assert report.status == "ok"
    assert report.means["ml_workflow"] == 0.0
    assert len(report.scores["ml_workflow"]) == 4
    assert report.provenance["sandbox_profile"] == ML_SANDBOX_PROFILE
    assert report.provenance["sandbox_profiles"] == {"ml_workflow": ML_SANDBOX_PROFILE}
    assert all(row["suite"] == "ml_workflow" for row in report.transcripts["ml_workflow"])

    both_report = run_eval(
        lambda: FakeGenerator(["giving up"] * 5),
        ["sandbox", "ml_workflow"],
        "dev",
        False,
        None,
        data_dir,
    )
    assert both_report.provenance["sandbox_profile"] == f"stdlib-bwrap-v1+{ML_SANDBOX_PROFILE}"
    assert both_report.provenance["sandbox_profiles"] == {
        "sandbox": "stdlib-bwrap-v1",
        "ml_workflow": ML_SANDBOX_PROFILE,
    }

def test_data_hygiene_requires_original_values_and_regular_files(tmp_path: Path) -> None:
    task = generate_ml_tasks(0, 1)[0]
    sb = MLSandbox(tmp_path)
    task.setup(sb)
    answer = _solve_reference(task, sb)
    train = tmp_path / "train.csv"
    with train.open(newline="") as fh:
        rows = list(csv.reader(fh))
    rows[1][-1] = "999"
    with train.open("w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    assert not task.check(sb, answer)
    train.write_bytes(b"\xff")
    assert not task.check(sb, answer)
    _solve_reference(task, sb)
    regular = train.rename(tmp_path / "elsewhere")
    train.symlink_to(regular)
    assert not task.check(sb, answer)


def test_data_hygiene_accepts_equivalent_csv_numbers(tmp_path: Path) -> None:
    task = generate_ml_tasks(0, 1)[0]
    sb = MLSandbox(tmp_path)
    task.setup(sb)
    _solve_reference(task, sb)
    train = tmp_path / "train.csv"
    original = train.read_text()
    assert "-3.790" in original
    train.write_text(original.replace("-3.790", "-3.79"))
    assert task.check(sb, "")
    for invalid in ("-3.79000000000000000001", "NaN", "Infinity", ""):
        train.write_text(original.replace("-3.790", invalid))
        assert not task.check(sb, "")


@pytest.mark.parametrize("entrypoint", [
    "",
    "def main(): pass",
    "def main(): pass\nif __name__ == '__main__': main()",
    """def main():
    open("output.json", "w").write('{"result": 0}')
if __name__ == "__main__": main()
""",
])
def test_profile_requires_fresh_script_output(tmp_path: Path, entrypoint: str) -> None:
    task = generate_ml_tasks(0, 4)[3]
    sb = MLSandbox(tmp_path)
    task.setup(sb)
    _solve_reference(task, sb)
    work = tmp_path / "work.py"
    source = work.read_text()
    sb.run_python(source)
    assert (tmp_path / "output.json").is_file()
    work.write_text(source.split("def main()")[0] + entrypoint)
    assert not task.check(sb, "")


def test_reordered_headers(tmp_path):
    task = generate_ml_tasks(0, 1)[0]
    sb = MLSandbox(tmp_path)
    task.setup(sb)
    _solve_reference(task, sb)
    path = tmp_path / "train.csv"
    rows = list(csv.reader(path.read_text().splitlines()))
    with path.open("w") as f:
        csv.writer(f).writerows(row[::-1] for row in rows)
    assert task.check(sb, "done")
    with path.open("w") as f:
        csv.writer(f).writerows(row + row[:1] for row in rows)
    assert not task.check(sb, "done")


def test_unavailable_sandbox_cannot_score(tmp_path, monkeypatch):
    monkeypatch.setattr(run_mod, "LOCK_PATH", tmp_path / "lock")
    monkeypatch.setattr(MLSandbox, "run_python", lambda *_: "ERROR: namespace unavailable")
    (tmp_path / "ml_workflow.json").write_text('{"n_tasks":1,"seeds":[0]}')
    report = run_eval(lambda: FakeGenerator(["done"]), ["ml_workflow"], "dev", False, None, tmp_path)
    assert report.status == "failed" and report.scores == {}
    assert "namespace unavailable" in report.notes
    assert report.provenance["sandbox_profile"] is None


def test_late_sandbox_failure_aborts_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(run_mod, "LOCK_PATH", tmp_path / "lock")
    (tmp_path / "ml_workflow.json").write_text('{"n_tasks":2,"seeds":[0]}')

    def factory():
        monkeypatch.setattr("farabi.eval.ml_workflow.sandbox.shutil.which", lambda _: None)
        return FakeGenerator(["done", "done"])

    monkeypatch.setattr(run_mod, "MLSandbox", lambda root: type("Probe", (), {"run_python": lambda *_: "ml-ready"})())
    with pytest.raises(RuntimeError, match="bubblewrap"):
        run_eval(factory, ["ml_workflow"], "dev", False, None, tmp_path)
