import json
import re
from collections import Counter

import pytest

from farabi.eval.sandbox.loop import run_task
from farabi.eval.sandbox.tasks import FAMILIES, generate_tasks
from farabi.eval.sandbox.tools import Sandbox
from farabi.eval.types import ToolCall
from farabi.models.fake import FakeGenerator


def tag(name: str, **args) -> str:
    return f'<tool_call>{json.dumps({"name": name, "arguments": args})}</tool_call>'


def family(task) -> str:
    return task.id.rsplit("-", 1)[1]


def oracle(task, scratch: Sandbox) -> tuple[list[str], str]:
    """A white-box agent: works the task out from a scratch copy of its sandbox.

    Returns the scripted tool turns (raw model outputs) and the final answer.
    """
    task.setup(scratch)
    root, kind = scratch.root, family(task)
    if kind == "ledger":
        files = sorted(p for p in (root / "ledger").iterdir())
        total = sum(int(re.search(r"amount: (\d+)", p.read_text()).group(1)) for p in files)
        reads = "".join(tag("read_file", path=f"ledger/{p.name}") for p in files)
        return [tag("list_files"), reads, tag("write_file", path="summary.txt", content=str(total))], f"The total is {total}."
    if kind == "lookup":
        project = re.search(r"Project (\w+)", task.prompt).group(1)
        out = scratch.call(ToolCall("search_docs", {"query": f"Project {project}"}))
        person = re.search(rf"Project {project} is led by (\w+ \w+)\.", out).group(1)
        turns = [tag("search_docs", query=f"Project {project}"), tag("search_docs", query=person)]
        out = scratch.call(ToolCall("search_docs", {"query": person}))
        city = re.search(rf"{person} works in the (\w+) office", out).group(1)
        if "room code" not in task.prompt:
            return turns, f"The lead works in {city}."
        out = scratch.call(ToolCall("search_docs", {"query": f"{city} office room code"}))
        code = re.search(rf"The {city} office uses room code ([A-Z]-\d+)\.", out).group(1)
        return turns + [tag("search_docs", query=f"{city} office room code")], f"The room code is {code}."
    if kind == "compute":
        formula = re.search(r"compute `([^`]+)`", task.prompt).group(1)
        values = dict(line.split(": ") for line in (root / "inputs.txt").read_text().splitlines())
        result = round(eval(formula, {}, {k: float(v) for k, v in values.items()}), 2)
        return [tag("read_file", path="inputs.txt"), tag("write_file", path="result.txt", content=f"{result:.2f}")], f"Result: {result:.2f}"
    if kind == "program":
        name = re.search(r"program to (\w+\.py)", task.prompt).group(1)
        p = task.prompt
        if name == "collatz.py":
            n = re.search(r"starting at (\d+)", p).group(1)
            src = f"n = {n}\nsteps = 0\nwhile n != 1:\n    n = n // 2 if n % 2 == 0 else 3 * n + 1\n    steps += 1\nprint(steps)\n"
        elif name == "primes.py":
            n = re.search(r"below (\d+)", p).group(1)
            src = f"print(sum(q for q in range(2, {n}) if all(q % d for d in range(2, int(q ** 0.5) + 1))))\n"
        elif name == "fib.py":
            k, m = re.search(r"F\((\d+)\) modulo (\d+)", p).groups()
            src = f"a, b = 1, 1\nfor _ in range({k} - 1):\n    a, b = b, a + b\nprint(a % {m})\n"
        else:
            n, d = re.search(r"from 1 to (\d+) inclusive contain the digit (\d)", p).groups()
            src = f"print(sum('{d}' in str(i) for i in range(1, {n} + 1)))\n"
        value = scratch.call(ToolCall("run_python", {"code": src})).strip()
        return [tag("write_file", path=name, content=src) + tag("run_python", code=src)], f"It prints {value}."
    assert kind == "fix"
    old, new = re.search(r"Port (\d+) has been retired.*`port = (\d+)`", task.prompt, re.S).groups()
    writes, changed = "", []
    for p in sorted((root / "config").iterdir()):
        text = p.read_text()
        if f"port = {old}\n" in text:
            writes += tag("write_file", path=f"config/{p.name}", content=text.replace(f"port = {old}\n", f"port = {new}\n"))
            changed.append(p.name)
    return [tag("list_files"), writes], "Changed: " + ", ".join(changed)


def test_generate_tasks_is_deterministic():
    assert [t.id for t in generate_tasks(7, 5)] == [t.id for t in generate_tasks(7, 5)]
    assert [t.prompt for t in generate_tasks(7, 5)] == [t.prompt for t in generate_tasks(7, 5)]


def test_every_generated_task_needs_at_least_two_steps():
    assert all(t.min_steps >= 2 for t in generate_tasks(0, 50))


def test_families_are_balanced_and_at_least_five():
    counts = Counter(family(t) for t in generate_tasks(0, 200))
    assert set(counts) == set(FAMILIES) and len(FAMILIES) >= 5
    assert set(counts.values()) == {200 // len(FAMILIES)}


def test_split_follows_seed():
    assert all(t.id.startswith("dev-") for t in generate_tasks(999, 5))
    assert all(t.id.startswith("heldout-") for t in generate_tasks(1000, 5))
    assert {t.prompt for t in generate_tasks(0, 25)} != {t.prompt for t in generate_tasks(1000, 25)}
    with pytest.raises(ValueError):
        generate_tasks(-1, 5)


def test_setup_is_deterministic(tmp_path):
    for task in generate_tasks(3, 10):
        a, b = Sandbox(tmp_path / "a" / task.id), Sandbox(tmp_path / "b" / task.id)
        task.setup(a)
        task.setup(b)
        files = lambda sb: {p.relative_to(sb.root): p.read_text() for p in sb.root.rglob("*") if p.is_file()}
        assert files(a) == files(b) and a.docs == b.docs


def test_correct_agent_passes_every_family(tmp_path):
    for task in generate_tasks(0, 25):
        turns, answer = oracle(task, Sandbox(tmp_path / task.id))
        run = run_task(FakeGenerator(turns + [answer]), task, seed=0)
        assert run.success, task.id
        assert run.steps == len(turns) + 1 and run.malformed_calls == 0


def test_lazy_agent_fails_every_family():
    for task in generate_tasks(0, 10):
        assert not run_task(FakeGenerator(["I am done."]), task, seed=0).success, task.id


def test_right_answer_without_sandbox_work_fails(tmp_path):
    for task in generate_tasks(0, 10):
        if family(task) == "lookup":
            continue
        _, answer = oracle(task, Sandbox(tmp_path / task.id))
        assert not run_task(FakeGenerator([answer]), task, seed=0).success, task.id


def test_lookup_answer_naming_every_candidate_fails(tmp_path):
    for task in [t for t in generate_tasks(0, 25) if family(t) == "lookup"]:
        sb = Sandbox(tmp_path / task.id)
        turns, answer = oracle(task, sb)
        everything = answer + " " + " ".join(sb.docs.values())
        assert not run_task(FakeGenerator(turns + [everything]), task, seed=0).success, task.id
