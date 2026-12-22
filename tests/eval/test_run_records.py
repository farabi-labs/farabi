import json
from pathlib import Path

from farabi.cards.leaderboard import build_leaderboard
from farabi.cards.schema import ExperimentCard, Result, load_card, save_card
from farabi.eval import run as run_mod
from farabi.eval.run import run_eval, save_report
from farabi.eval.stats import paired_bootstrap
from farabi.models.fake import FakeGenerator

TINY = Path(__file__).parent / "fixtures" / "tiny"


def _card(tmp_path) -> Path:
    path = tmp_path / "exp" / "card.yaml"
    save_card(ExperimentCard("exp", "farabi-0", "baseline", "measure", "h", "c", "m", "w", 1.0, None, None), path)
    return path


def _run(tmp_path, monkeypatch, card=None):
    monkeypatch.setattr(run_mod, "LOCK_PATH", tmp_path / "gpu.lock")
    n = sum(1 for _ in (TINY / "reasoning.jsonl").open())
    return run_eval(lambda: FakeGenerator(["no idea"] * n), ["reasoning"], "dev", False, card, TINY)


def test_successful_run_records_a_measured_result_with_hardware(tmp_path, monkeypatch):
    card = _card(tmp_path)
    report = _run(tmp_path, monkeypatch, card)
    result = load_card(card).result
    assert result.status == "measured"
    assert result.scores == {"dev/reasoning": report.means["reasoning"]}
    assert result.hardware["ram_gb"] > 0


def test_measured_is_not_shown_as_a_tie(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, _card(tmp_path))
    board = build_leaderboard(tmp_path)
    assert "| measured |" in board and "| tie |" not in board


def test_card_written_before_the_hardware_field_still_loads(tmp_path):
    path = _card(tmp_path)
    text = path.read_text().replace("result: null", "")
    text += "result:\n  status: win\n  scores: {}\n  peak_vram_mib: null\n  tokens_per_s: null\n"
    text += "  gpu_hours: 0.1\n  notes: old\n  verified_by: null\n"
    path.write_text(text)
    assert load_card(path).result.hardware is None


def test_saved_reports_feed_the_paired_bootstrap(tmp_path, monkeypatch):
    report = _run(tmp_path, monkeypatch)
    save_report(report, "fake@bf16", "dev", tmp_path / "a.json")
    save_report(report, "fake@bf16", "dev", tmp_path / "b.json")
    a, b = (json.loads((tmp_path / f).read_text()) for f in ("a.json", "b.json"))
    assert a["scores"]["reasoning"] == report.scores["reasoning"]
    assert paired_bootstrap(a["scores"]["reasoning"], b["scores"]["reasoning"]).mean_diff == 0
    assert a["hardware"]["torch"]


def test_crash_after_load_leaves_a_failed_result_and_still_raises(tmp_path, monkeypatch):
    import pytest

    card = _card(tmp_path)
    monkeypatch.setattr(run_mod, "LOCK_PATH", tmp_path / "gpu.lock")
    with pytest.raises(IndexError):  # an empty script: the generator fails on the first item
        run_eval(lambda: FakeGenerator([]), ["reasoning"], "dev", False, card, TINY)
    result = load_card(card).result
    assert result.status == "failed" and "IndexError" in result.notes


def test_save_report_writes_provenance_submetrics_and_transcripts(tmp_path, monkeypatch):
    monkeypatch.setattr(run_mod, "LOCK_PATH", tmp_path / "gpu.lock")
    script = ['<tool_call>{"name":"add","arguments":{"a":1,"b":2}}</tool_call>', "Hello!", "So 42", "Answer (C)."]
    report = run_eval(lambda: FakeGenerator(script), ["toolcall", "reasoning"], "dev", False, None, TINY)
    out = tmp_path / "r.json"
    save_report(report, "fake@bf16", "dev", out)

    data = json.loads(out.read_text())
    prov = data["provenance"]
    for key in (
        "git_sha",
        "git_dirty",
        "parser_version",
        "extractor_version",
        "kernel_backends",
        "wall_seconds",
        "monotonic_seconds",
        "run_kind",
    ):
        assert key in prov
    assert prov["run_kind"] == "full"
    assert prov["parser_version"] == "strict-v1"
    assert data["sub_metrics"]["toolcall_overall"] == 1.0
    assert data["sub_metrics"]["toolcall_exec"] == 1.0
    assert data["sub_metrics"]["toolcall_abstention"] == 1.0

    tpath = tmp_path / "r.transcripts.jsonl"
    assert tpath.exists()
    rows = [json.loads(line) for line in tpath.read_text().splitlines()]
    assert len(rows) == 4
    expected_keys = {"suite", "id", "raw_text", "parsed_calls", "malformed", "n_tokens", "seconds", "score"}
    for row in rows:
        assert set(row.keys()) == expected_keys
    assert rows[0]["parsed_calls"] == [{"name": "add", "arguments": {"a": 1, "b": 2}}]


def test_sandbox_transcript_preserves_turns_and_parsed_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(run_mod, "LOCK_PATH", tmp_path / "gpu.lock")
    script = [
        '<tool_call>{"name":"list_files","arguments":{}}</tool_call>'
        '<tool_call>{"name":"bogus_tool","arguments":{}}</tool_call>',
        "Done",
        "Done",
    ]
    report = run_eval(lambda: FakeGenerator(script), ["sandbox"], "dev", False, None, TINY)
    row = report.transcripts["sandbox"][0]
    turns = row["turns"]
    assert len(turns) == 2
    assert turns[0]["parsed_calls"] == [
        {"name": "list_files", "arguments": {}},
        {"name": "bogus_tool", "arguments": {}},
    ]
    assert len(turns[0]["tool_results"]) == 2
    assert turns[0]["tool_results"][0]["name"] == "list_files"
    assert turns[0]["tool_results"][0]["is_error"] is False
    assert turns[0]["tool_results"][1]["name"] == "bogus_tool"
    assert turns[0]["tool_results"][1]["is_error"] is True
    assert "unknown tool" in turns[0]["tool_results"][1]["content"]
    assert len(row["tool_errors"]) == 1
    assert row["malformed"] is True
    assert turns[1]["raw_text"] == "Done"
    assert row["parsed_calls"] == [
        {"name": "list_files", "arguments": {}},
        {"name": "bogus_tool", "arguments": {}},
    ]


def test_screen_run_uses_screen_keys_and_never_overwrites_full_result(tmp_path, monkeypatch):
    monkeypatch.setattr(run_mod, "LOCK_PATH", tmp_path / "gpu.lock")
    card = _card(tmp_path)
    full_script = [
        '<tool_call>{"name":"add","arguments":{"a":1,"b":2}}</tool_call>',
        "Hello!",
    ]
    run_eval(lambda: FakeGenerator(full_script), ["toolcall"], "dev", False, card, TINY)
    full_result = load_card(card).result
    assert "dev/toolcall" in full_result.scores

    screen_report = run_eval(
        lambda: FakeGenerator(["wrong"]),
        ["toolcall"],
        "dev",
        False,
        card,
        TINY,
        limit=1,
    )
    assert "did not overwrite" in screen_report.notes
    assert load_card(card).result.scores == full_result.scores

    screen_card = _card(tmp_path / "screen")
    run_eval(
        lambda: FakeGenerator(["wrong"]),
        ["toolcall"],
        "dev",
        False,
        screen_card,
        TINY,
        limit=1,
    )
    screen_result = load_card(screen_card).result
    assert "screen/dev/toolcall" in screen_result.scores
    assert "dev/toolcall" not in screen_result.scores
    assert screen_result.notes.startswith("[screen] ")

    # A failing or crashing screen run must not overwrite an existing full measured result.
    import pytest
    from farabi.eval.types import ModelLoadError

    def _fail_load():
        raise ModelLoadError("OOM on screen load")

    fail_report = run_eval(_fail_load, ["toolcall"], "dev", False, card, TINY, limit=1)
    assert fail_report.status == "failed"
    assert "did not overwrite" in fail_report.notes
    assert load_card(card).result.status == "measured"
    assert load_card(card).result.scores == full_result.scores

    with pytest.raises(IndexError):
        run_eval(lambda: FakeGenerator([]), ["toolcall"], "dev", False, card, TINY, limit=1)
    assert load_card(card).result.status == "measured"
    assert load_card(card).result.scores == full_result.scores


def test_run_eval_empty_string_parser_mode_is_rejected(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(run_mod, "LOCK_PATH", tmp_path / "gpu.lock")

    class EmptyModeGen(FakeGenerator):
        parser_mode = ""

    with pytest.raises(ValueError, match="parser_mode"):
        run_eval(lambda: EmptyModeGen(["ok", "ok"]), ["reasoning"], "dev", False, None, TINY)


def test_limit_marks_run_kind_screen(tmp_path, monkeypatch):
    monkeypatch.setattr(run_mod, "LOCK_PATH", tmp_path / "gpu.lock")
    report = run_eval(
        lambda: FakeGenerator(['<tool_call>{"name":"add","arguments":{"a":1,"b":2}}</tool_call>']),
        ["toolcall"],
        "dev",
        False,
        None,
        TINY,
        limit=1,
    )
    assert report.provenance["run_kind"] == "screen"
