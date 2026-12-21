import json
from pathlib import Path

import pytest

from farabi import cli
from farabi.cards.schema import ExperimentCard, load_card, save_card
from farabi.eval import run
from farabi.eval.run import EvalReport, HeldOutRefused, run_eval
from farabi.eval.types import ModelLoadError
from farabi.gpu.queue import current_holder
from farabi.models.fake import FakeGenerator

TINY = Path(__file__).parent / "fixtures" / "tiny"
GOOD_CALL = '<tool_call>{"name":"add","arguments":{"a":1,"b":2}}</tool_call>'
HELDOUT_CALL = '<tool_call>{"name":"add","arguments":{"a":5,"b":7}}</tool_call>'
# toolcall (2 dev items), sandbox (2 tasks x 1 seed, each answered at once), reasoning (2 dev items)
FULL_SCRIPT = [GOOD_CALL, "Hello!", "I give up.", "I give up.", "So 42", "The answer is (C)."]


@pytest.fixture(autouse=True)
def _private_lock_and_cwd(tmp_path, monkeypatch):
    """Keep the fake runs off the real GPU slot, and the held-out log inside tmp_path."""
    monkeypatch.setattr(run, "LOCK_PATH", tmp_path / "gpu.lock")
    monkeypatch.chdir(tmp_path)


def _card(tmp_path: Path) -> Path:
    path = tmp_path / "experiments" / "exp-1" / "card.yaml"
    save_card(
        ExperimentCard(
            id="exp-1", track="farabi-0", axis="baseline", rung="measure", hypothesis="h", change="none",
            metric="toolcall", win_margin="CI excludes 0", gpu_budget_hours=1.0, baseline_id=None, result=None,
        ),
        path,
    )
    return path


def test_heldout_without_final_is_refused(tmp_path):
    called = []

    def factory():
        called.append(1)
        return FakeGenerator([HELDOUT_CALL])

    with pytest.raises(HeldOutRefused):
        run_eval(factory, ["toolcall"], "heldout", final=False, card_path=None, data_dir=TINY)
    assert called == []  # refused before any model is loaded
    assert not (tmp_path / "experiments" / "heldout_log.jsonl").exists()


def test_heldout_with_final_is_logged(tmp_path):
    card = _card(tmp_path)
    report = run_eval(lambda: FakeGenerator([HELDOUT_CALL]), ["toolcall"], "heldout", True, card, TINY)
    assert report.status == "ok" and report.scores == {"toolcall": [1.0]}
    lines = (tmp_path / "experiments" / "heldout_log.jsonl").read_text().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["model"] == "fake" and entry["card_id"] == "exp-1" and entry["time"]


def test_load_failure_writes_failed_result_to_card(tmp_path):
    card = _card(tmp_path)

    def factory():
        raise ModelLoadError("CUDA out of memory")

    report = run_eval(factory, ["toolcall", "reasoning"], "dev", False, card, TINY)
    assert isinstance(report, EvalReport)
    assert report.status == "failed" and "out of memory" in report.notes
    result = load_card(card).result
    assert result.status == "failed"
    assert "out of memory" in result.notes


def test_run_eval_with_fake_generator_reports_all_suites(tmp_path):
    report = run_eval(
        lambda: FakeGenerator(FULL_SCRIPT), ["toolcall", "sandbox", "reasoning"], "dev", False, None, TINY
    )
    assert report.status == "ok"
    assert report.scores == {"toolcall": [1.0, 1.0], "sandbox": [0.0, 0.0], "reasoning": [1.0, 1.0]}
    assert report.means == {"toolcall": 1.0, "sandbox": 0.0, "reasoning": 1.0}
    assert report.tokens_per_s > 0 and report.gpu_hours > 0
    assert not (tmp_path / "experiments" / "heldout_log.jsonl").exists()  # dev runs are not logged


def test_run_eval_takes_the_gpu_slot(tmp_path):
    lock = tmp_path / "gpu.lock"
    seen = []

    class Probe(FakeGenerator):
        def generate(self, *args, **kwargs):
            seen.append(current_holder(lock))
            return super().generate(*args, **kwargs)

    def factory():
        seen.append(current_holder(lock))
        return Probe([GOOD_CALL, "Hello!"])

    run_eval(factory, ["toolcall"], "dev", False, None, TINY)
    assert len(seen) == 3 and all(h is not None and h["job"].startswith("eval:") for h in seen)
    assert current_holder(lock) is None


def test_unknown_suite_is_refused_before_loading():
    with pytest.raises(ValueError, match="nonsense"):
        run_eval(lambda: pytest.fail("factory called"), ["nonsense"], "dev", False, None, TINY)


def test_cli_heldout_without_final_exits_nonzero(capsys):
    code = cli.main(["eval", "--model", "x", "--precision", "4bit", "--split", "heldout", "--data-dir", str(TINY)])
    assert code == 2 and "--final" in capsys.readouterr().err


def test_cli_eval_requires_precision():
    with pytest.raises(SystemExit):
        cli.main(["eval", "--model", "x", "--data-dir", str(TINY)])


def test_cli_eval_accepts_parser_and_norm_modes():
    parser = cli.build_parser()
    defaults = parser.parse_args(["eval", "--model", "x", "--precision", "bf16"])
    assert defaults.parser_mode == "strict-v1"
    assert defaults.norm_mode == "bfcl-loose"
    custom = parser.parse_args([
        "eval", "--model", "x", "--precision", "bf16",
        "--parser-mode", "xml-pylit-v1", "--norm-mode", "strict",
    ])
    assert custom.parser_mode == "xml-pylit-v1"
    assert custom.norm_mode == "strict"
    with pytest.raises(SystemExit):
        parser.parse_args(["eval", "--model", "x", "--precision", "bf16", "--parser-mode", "bad"])
    with pytest.raises(SystemExit):
        parser.parse_args(["eval", "--model", "x", "--precision", "bf16", "--norm-mode", "bad"])


def test_hf_generator_rejects_unknown_parser_mode():
    from farabi.models.hf import HFGenerator

    with pytest.raises(ValueError, match="parser_mode"):
        HFGenerator("unused-model", "bf16", parser_mode="bogus")


def test_run_eval_resolves_parser_mode_from_generator(tmp_path):
    class XmlGen(FakeGenerator):
        parser_mode = "xml-pylit-v1"

    report = run_eval(
        lambda: XmlGen([GOOD_CALL, "Hello!"]),
        ["toolcall"],
        "dev",
        False,
        None,
        TINY,
    )
    assert report.status == "ok"
    assert report.provenance["parser_version"] == "xml-pylit-v1"

    with pytest.raises(ValueError, match="parser_mode"):
        run_eval(
            lambda: XmlGen([GOOD_CALL, "Hello!"]),
            ["toolcall"],
            "dev",
            False,
            None,
            TINY,
            parser_mode="strict-v1",
        )


def test_cli_leaderboard_writes_file(tmp_path):
    _card(tmp_path)
    assert cli.main(["leaderboard"]) == 0
    assert "exp-1" in (tmp_path / "LEADERBOARD.md").read_text()


@pytest.mark.gpu
def test_end_to_end_smoke_on_smoke_model(tmp_path, monkeypatch, capsys):
    from farabi.gpu.queue import DEFAULT_LOCK
    from farabi.models.hf import SMOKE_MODEL

    monkeypatch.setattr(run, "LOCK_PATH", DEFAULT_LOCK)  # the real slot, already held by conftest
    argv = ["eval", "--model", SMOKE_MODEL, "--precision", "bf16", "--suites", "toolcall,sandbox,reasoning",
            "--split", "dev", "--data-dir", str(TINY)]
    assert cli.main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    assert set(report["suites"]) == {"toolcall", "sandbox", "reasoning"}
    assert report["status"] == "ok" and report["peak_vram_mib"] > 0 and report["tokens_per_s"] > 0
