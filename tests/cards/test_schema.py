import pytest

from farabi.cards.schema import (
    CardNotPreRegistered,
    ExperimentCard,
    Result,
    load_card,
    record_result,
    save_card,
    validate,
)


def make_card(**overrides) -> ExperimentCard:
    fields = dict(
        id="a-001",
        track="farabi-0",
        axis="A",
        rung="probe",
        hypothesis="Looping block 12 twice raises tool-call accuracy.",
        change="Run block 12 twice per forward pass.",
        metric="toolcall_accuracy",
        win_margin="paired-bootstrap 95% interval excludes zero",
        gpu_budget_hours=1.5,
        baseline_id=None,
        result=None,
    )
    fields.update(overrides)
    return ExperimentCard(**fields)


def test_round_trip(tmp_path):
    result = Result(
        status="win",
        scores={"toolcall_accuracy": 0.61, "reasoning": 58.0},
        peak_vram_mib=6120.5,
        tokens_per_s=31.2,
        gpu_hours=0.8,
        notes="first try",
        verified_by=None,
    )
    card = make_card(baseline_id="baseline-001", result=result)
    path = tmp_path / "a-001" / "card.yaml"
    save_card(card, path)
    assert load_card(path) == card


def test_validate_rejects_budget_over_six_hours():
    errors = validate(make_card(gpu_budget_hours=6.5))
    assert any("exceeds 6 h; needs owner approval" in e for e in errors)
    assert validate(make_card(gpu_budget_hours=6.0)) == []


def test_result_refused_without_pre_registration(tmp_path):
    path = tmp_path / "card.yaml"
    save_card(make_card(win_margin=""), path)
    result = Result(
        status="win", scores={"toolcall_accuracy": 0.7}, peak_vram_mib=None,
        tokens_per_s=None, gpu_hours=0.5, notes="", verified_by=None,
    )
    with pytest.raises(CardNotPreRegistered):
        record_result(path, result)
    assert load_card(path).result is None


def test_record_result_appends_to_pre_registered_card(tmp_path):
    path = tmp_path / "card.yaml"
    save_card(make_card(), path)
    result = Result(
        status="failed", scores={}, peak_vram_mib=None, tokens_per_s=None,
        gpu_hours=0.1, notes="CUDA out of memory", verified_by=None,
    )
    record_result(path, result)
    assert load_card(path).result == result


def test_unknown_key_in_card_file_is_an_error(tmp_path):
    path = tmp_path / "card.yaml"
    save_card(make_card(), path)
    path.write_text(path.read_text() + "colour: blue\n")
    with pytest.raises(ValueError, match="colour"):
        load_card(path)


def test_validate_rejects_bad_literals():
    errors = validate(make_card(track="cloud", axis="E", rung="full-train"))
    assert len(errors) == 3


def test_nan_budget_is_invalid():
    assert validate(make_card(gpu_budget_hours=float("nan")))


def test_invalid_measurement_is_never_persisted(tmp_path):
    path = tmp_path / "card.yaml"
    save_card(make_card(), path)
    with pytest.raises(ValueError):
        record_result(path, Result("measured", {"score": float("nan")}, None, None, 0, "", None))
    assert load_card(path).result is None


def test_blank_verifier_is_unverified():
    from farabi.cards.leaderboard import _row
    result = Result("win", {"score": 1}, None, None, 0, "", " ")
    assert "unverified" in _row(make_card(result=result))
