import argparse
from pathlib import Path

import pytest

from farabi.cards.schema import ExperimentCard, load_card, save_card
from farabi.gpu.queue import DEFAULT_LOCK, current_holder
from farabi.micro.train import MicroConfig, MicroResult, register_cli, train_micro


@pytest.fixture
def pattern(tmp_path) -> Path:
    path = tmp_path / "pattern.txt"
    path.write_bytes(b"the quick brown fox. " * 400)
    return path


def cfg(data_path: Path, **overrides) -> MicroConfig:
    kwargs = dict(
        block="baseline", d_model=32, n_layers=2, n_heads=4, loops=1, seq_len=32,
        batch_size=8, max_steps=200, max_minutes=10.0, seed=0, data_path=data_path,
        device="cpu",
    )
    kwargs.update(overrides)
    return MicroConfig(**kwargs)


def test_same_seed_same_first_loss(pattern):
    a = train_micro(cfg(pattern, max_steps=3), None)
    b = train_micro(cfg(pattern, max_steps=3), None)
    c = train_micro(cfg(pattern, max_steps=3, seed=1), None)
    assert a.val_loss == b.val_loss
    assert a.val_loss != c.val_loss


def test_loss_falls_on_a_repeating_pattern(pattern):
    first = train_micro(cfg(pattern, max_steps=0), None)
    final = train_micro(cfg(pattern, max_steps=200), None)
    assert first.steps == 0 and final.steps == 200
    assert final.val_loss < 0.5 * first.val_loss


def test_max_minutes_stops_training(pattern):
    r = train_micro(cfg(pattern, max_steps=1_000_000, max_minutes=1e-4), None)
    assert r.steps < 1_000_000
    assert r.minutes < 0.5


def test_gpu_run_over_six_hours_is_refused(pattern):
    with pytest.raises(ValueError, match="6 h"):
        train_micro(cfg(pattern, device="cuda", max_minutes=6 * 60 + 1), None)


def test_result_is_recorded_on_card(pattern, tmp_path):
    card_path = tmp_path / "micro-001" / "card.yaml"
    save_card(
        ExperimentCard(
            id="micro-001", track="explore", axis="baseline", rung="micro",
            hypothesis="The plain block learns a repeating pattern.", change="none",
            metric="val_loss", win_margin="lower val_loss than baseline", gpu_budget_hours=0.1,
            baseline_id=None, result=None,
        ),
        card_path,
    )
    r = train_micro(cfg(pattern, max_steps=5), card_path)
    result = load_card(card_path).result
    assert result is not None
    assert result.scores["val_loss"] == pytest.approx(r.val_loss)
    assert result.scores["params"] == r.params


def test_failed_run_writes_failed_result_to_card(pattern, tmp_path):
    card_path = tmp_path / "micro-002" / "card.yaml"
    save_card(
        ExperimentCard(
            id="micro-002", track="explore", axis="B", rung="micro",
            hypothesis="h", change="c", metric="val_loss", win_margin="m",
            gpu_budget_hours=0.1, baseline_id=None, result=None,
        ),
        card_path,
    )
    with pytest.raises(ValueError):
        train_micro(cfg(pattern, d_model=30, n_heads=4), card_path)  # 30 not divisible by 4
    result = load_card(card_path).result
    assert result.status == "failed"
    assert "divisible" in result.notes


def test_register_cli_adds_micro_subcommand(pattern):
    parser = argparse.ArgumentParser()
    register_cli(parser.add_subparsers(dest="command"))
    args = parser.parse_args(
        ["micro", "--block", "baseline", "--d-model", "256", "--layers", "6", "--heads", "8",
         "--minutes", "20", "--data", str(pattern)]
    )
    assert args.command == "micro"
    assert (args.block, args.d_model, args.layers, args.heads, args.minutes) == ("baseline", 256, 6, 8, 20.0)
    assert args.data == pattern
    assert args.loops == 1 and args.card is None
    assert callable(args.func)


def test_cli_func_runs_a_short_training(pattern, capsys):
    parser = argparse.ArgumentParser()
    register_cli(parser.add_subparsers(dest="command"))
    args = parser.parse_args(
        ["micro", "--d-model", "32", "--layers", "1", "--heads", "4", "--seq-len", "16",
         "--batch-size", "4", "--steps", "2", "--data", str(pattern), "--device", "cpu"]
    )
    assert args.func(args) == 0
    assert "val_loss" in capsys.readouterr().out


@pytest.mark.gpu
def test_cuda_run_takes_the_gpu_slot_and_measures_vram(pattern, monkeypatch):
    import farabi.micro.train as train

    seen = []
    real_slot = train.gpu_slot

    def spy(job, *a, **kw):
        seen.append(job)
        return real_slot(job, *a, **kw)

    monkeypatch.setattr(train, "gpu_slot", spy)
    r = train_micro(cfg(pattern, max_steps=5, device="cuda"), None)
    assert seen and seen[0].startswith("micro:")
    assert current_holder(DEFAULT_LOCK) is not None  # conftest still holds it for this test
    assert r.peak_vram_mib > 0
    assert isinstance(r, MicroResult)
