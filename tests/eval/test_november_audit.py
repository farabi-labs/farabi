from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from farabi.eval import run
from farabi.eval.formats import parse_function_name
from farabi.eval.reasoning import score_answer
from farabi.eval.sandbox.loop import run_task
from farabi.eval.sandbox.tasks import generate_tasks
from farabi.eval.sandbox.tools import Sandbox
from farabi.eval.stats import BootResult, paired_bootstrap, reasoning_guard, verdict
from farabi.eval.toolcall import score_call
from farabi.eval.types import ToolCall, parse_tool_calls
from farabi.models.fake import FakeGenerator
from farabi.models import hf

TINY = Path(__file__).parent / "fixtures/tiny"


def test_guard_accepts_eval_means():
    assert reasoning_guard(.60, .58)
    assert not reasoning_guard(.60, .579)


def test_invalid_pair_is_not_a_tie():
    with pytest.raises(ValueError):
        paired_bootstrap([0], [float("nan")])


def test_invalid_interval_is_not_a_tie():
    with pytest.raises(ValueError):
        verdict(BootResult(0, float("nan"), 1))


def test_parallel_assignment():
    gold = [{"name": "f", "arguments": {"x": xs}} for xs in ([1, 2], [1])]
    for order in ((1, 2), (2, 1)):
        assert score_call([ToolCall("f", {"x": x}) for x in order], gold, True) == 1


def test_distinct_integer_ids():
    assert not score_call([ToolCall("f", {"x": 2**53 + 1})],
                          [{"name": "f", "arguments": {"x": 2**53}}])


@pytest.mark.parametrize("body", ['"x":NaN', '"x":1,"x":2'])
def test_invalid_json_arguments(body):
    assert parse_tool_calls('<tool_call>{"name":"f","arguments":{' + body + '}}</tool_call>') == ([], True)


@pytest.mark.parametrize("raw", ['<function name="f"><param name="x">1</param><param name="x">2</param></function>',
                                 '<function name="f"'])
def test_bad_xml_is_not_abstention(raw):
    assert parse_function_name(raw) == ([], True)


def test_empty_generation_cannot_earn_abstention():
    from farabi.eval.toolcall import run_toolcall
    assert run_toolcall(FakeGenerator([""]), [dict(messages=[], tools=[], gold=[])], 0) == [0]


@pytest.mark.parametrize("text,gold", [("2e3", "2000"), (".5", "0.5"), ("Final answer -3", "-3")])
def test_numeric_answers(text, gold):
    assert score_answer(text, gold) == 1


def test_sandbox_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "LOCK_PATH", tmp_path / "lock")
    monkeypatch.setattr(Sandbox, "run_python", lambda *_: "ERROR: bwrap unavailable")
    factory = Mock(return_value=FakeGenerator(["?", "?"]))
    report = run.run_eval(factory, ["sandbox"], "dev", False, None, TINY)
    assert report.status == "failed" and not report.scores and "bwrap" in report.notes
    factory.assert_not_called()


@pytest.mark.parametrize("limit", [-1, 0])
def test_bad_limit(limit, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "LOCK_PATH", tmp_path / "lock")
    with pytest.raises(ValueError, match="limit"):
        run.run_eval(lambda: FakeGenerator(["42"]), ["reasoning"], "dev", False, None, TINY, limit)


def test_ledger_requires_just_total(tmp_path):
    task = generate_tasks(0, 1)[0]
    sb = Sandbox(tmp_path)
    task.setup(sb)
    # 952 + 131 + 345 + 816 + 129
    (tmp_path / "summary.txt").write_text("0 or 2373")
    assert not task.check(sb, "2373")


def test_compute_requires_rounded_value(tmp_path):
    task = generate_tasks(0, 3)[2]
    sb = Sandbox(tmp_path)
    task.setup(sb)
    # 212.7 * 60 / 521 = 24.4952015..., rounded to 24.50
    (tmp_path / "result.txt").write_text("24.4952")
    assert not task.check(sb, "24.4952")


def test_lookup_requires_document_search(tmp_path):
    task = generate_tasks(0, 2)[1]
    sb = Sandbox(tmp_path)
    task.setup(sb)
    person = sb.docs["Project Plover"].split("led by ")[1].split(".")[0]
    city = sb.docs[person].split("the ")[1].split()[0]
    assert not run_task(FakeGenerator([city]), task, 0).success


@pytest.mark.parametrize("extra", ["file", "answer"])
def test_fix_requires_exact_changes(tmp_path, extra):
    task = generate_tasks(0, 5)[4]
    sb = Sandbox(tmp_path)
    task.setup(sb)
    for path in (tmp_path / "config").glob("*.ini"):
        path.write_text(path.read_text().replace("9090", "8443"))
    answer = "storage.ini gateway.ini reports.ini cache.ini"
    assert task.check(sb, answer)
    if extra == "file":
        (tmp_path / "extra").touch()
    else:
        answer += " auth.ini"
    assert not task.check(sb, answer)


@pytest.mark.parametrize("case", ["sample", "greedy", "tags"])
def test_generation_settings(monkeypatch, case):
    monkeypatch.setattr(hf, "gpu_slot", lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    gen = hf.HFGenerator.__new__(hf.HFGenerator)
    gen.name, gen.thinking = "stub", False
    gen.decoding = "sample" if case == "sample" else "greedy"
    gen.tokenizer, gen.model = Mock(), Mock()
    gen.tokenizer.apply_chat_template.return_value.to.return_value = {"input_ids": torch.tensor([[1]])}
    gen.model.generate.return_value = torch.tensor([[1, 2]])
    gen.model.generation_config.eos_token_id = None
    gen.format = "json-tags"
    gen.tags = hf.TAG_PAIRS[1]
    gen._parser = hf.get_parser(gen.format)
    gen.tokenizer.decode.return_value = '<|tool_call_start|>{"name":"f","arguments":{}}<|tool_call_end|>'
    result = gen.generate([], [], 10, 0)
    kwargs = gen.model.generate.call_args.kwargs
    if case == "sample":
        assert kwargs.get("do_sample") is True
    elif case == "greedy":
        assert kwargs.get("num_beams") == 1
    else:
        assert result.tool_calls == [ToolCall("f", {})]


def test_preregistration_before_load(tmp_path, monkeypatch):
    from farabi.cards.schema import CardNotPreRegistered, ExperimentCard, save_card
    monkeypatch.setattr(run, "LOCK_PATH", tmp_path / "lock")
    path = tmp_path / "card.yaml"
    save_card(ExperimentCard("id", "explore", "A", "probe", "", "c", "m", "w", 1, None, None), path)
    factory = Mock(return_value=FakeGenerator(["42", "C"]))
    with pytest.raises(CardNotPreRegistered):
        run.run_eval(factory, ["reasoning"], "dev", False, path, TINY)
    factory.assert_not_called()


@pytest.mark.parametrize("device,minutes", [("cuda:0", 361), ("cpu", 0)])
def test_micro_budget(tmp_path, device, minutes):
    from farabi.micro.train import MicroConfig, train_micro
    cfg = MicroConfig("baseline", 8, 1, 1, 2, 4, 2, 1, minutes, 0, tmp_path / "data", device)
    with pytest.raises(ValueError, match="max_minutes|device"):
        train_micro(cfg, None)


def test_blank_final_cannot_finish_task():
    from farabi.eval.sandbox.tasks import Task
    task = Task("t", "prompt", lambda sb: None, lambda sb, answer: True, 1)
    assert not run_task(FakeGenerator(["  "]), task, 0).success


def test_runtime_sandbox_failure(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda *_: None)
    call = '<tool_call>{"name":"run_python","arguments":{"code":"print(1)"}}</tool_call>'
    with pytest.raises(RuntimeError, match="bwrap"):
        run_task(FakeGenerator([call, "done"]), generate_tasks(0, 1)[0], 0)


def test_startup_timeout_is_not_model_timeout(tmp_path, monkeypatch):
    import subprocess
    proc = Mock(pid=123)
    proc.communicate.side_effect = subprocess.TimeoutExpired("bwrap", 5)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: proc)
    monkeypatch.setattr("os.killpg", lambda *_: None)
    with pytest.raises(RuntimeError, match="startup"):
        Sandbox(tmp_path, evaluating=True).run_python("print(1)")


def test_no_hit_is_not_lookup_evidence(tmp_path):
    task = generate_tasks(0, 2)[1]
    sb = Sandbox(tmp_path)
    task.setup(sb)
    person = sb.docs["Project Plover"].split("led by ")[1].split(".")[0]
    city = sb.docs[person].split("the ")[1].split()[0]
    sb.search_docs("xyzzy")
    assert not task.check(sb, city)


def test_wrong_scientific_ledger_answer(tmp_path):
    task = generate_tasks(0, 1)[0]
    sb = Sandbox(tmp_path)
    task.setup(sb)
    (tmp_path / "summary.txt").write_text("2373")
    assert not task.check(sb, "1e2373")


def test_wrong_fraction_not_denominator():
    assert score_answer("1/42", "42") == 0


def test_finite_json_float():
    raw = '<tool_call>{"name":"f","arguments":{"x":1e999}}</tool_call>'
    assert parse_tool_calls(raw) == ([], True)


def test_truncated_tool_call_is_malformed():
    assert parse_tool_calls("<tool_call") == ([], True)


def test_duplicate_suite_rejected_before_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "LOCK_PATH", tmp_path / "lock")
    with pytest.raises(ValueError, match="duplicate"):
        run.run_eval(lambda: FakeGenerator(["42", "C"] * 2), ["reasoning"] * 2, "dev", False, None, TINY)


def test_different_large_numeric_answers():
    assert score_answer(str(2**53 + 1), str(2**53)) == 0


def test_extreme_numeric_string_is_wrong_instead_of_crashing():
    pred = [ToolCall("f", {"x": "1e" + "9" * 40})]
    assert score_call(pred, [{"name": "f", "arguments": {"x": 1}}]) == 0


def test_limit_help_does_not_claim_random_sampling():
    from farabi.cli import build_parser
    import argparse
    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    assert "random sample" not in sub.choices["eval"].format_help()


def test_duplicate_seed_cannot_inflate_sample_size(tmp_path):
    (tmp_path / "sandbox.json").write_text('{"n_tasks": 1, "seeds": [0,0]}')
    with pytest.raises(ValueError, match="seed"):
        run._load_suite("sandbox", "dev", tmp_path)


def test_unfinished_thinking_cannot_earn_abstention():
    assert hf._answer("</think>first<think>unfinished") == ""


def test_nonfinite_generation_timing(tmp_path, monkeypatch):
    from farabi.eval.types import GenResult
    monkeypatch.setattr(run, "LOCK_PATH", tmp_path / "lock")
    gen = Mock()
    gen.parser_mode = "strict-v1"
    gen.generate.return_value = GenResult("42", [], False, 1, float("nan"))
    with pytest.raises(ValueError, match="seconds"):
        run.run_eval(lambda: gen, ["reasoning"], "dev", False, None, TINY)
