import json

from farabi.eval.sandbox.loop import TaskRun, run_task
from farabi.eval.sandbox.tasks import Task
from farabi.eval.sandbox.tools import Sandbox
from farabi.models.fake import FakeGenerator


def tag(name: str, **args) -> str:
    return f'<tool_call>{json.dumps({"name": name, "arguments": args})}</tool_call>'


class Recorder:
    """A FakeGenerator-like script player that also records what the loop showed it."""

    name = "recorder"

    def __init__(self, script):
        self._fake = FakeGenerator(script)
        self.seen: list[list[dict]] = []
        self.tools = None

    def generate(self, messages, tools, max_new_tokens, seed):
        self.seen.append([dict(m) for m in messages])
        self.tools = tools
        return self._fake.generate(messages, tools, max_new_tokens, seed)


def double_task() -> Task:
    """Read n from in.txt, write 2n to out.txt, answer 2n."""

    def setup(sb: Sandbox) -> None:
        (sb.root / "in.txt").write_text("21")

    def check(sb: Sandbox, answer: str) -> bool:
        out = sb.root / "out.txt"
        return out.is_file() and out.read_text().strip() == "42" and "42" in answer

    return Task("t-double", "Double the number in in.txt, write it to out.txt, reply with it.", setup, check, 3)


def test_scripted_correct_agent_succeeds(tmp_path):
    gen = Recorder([
        tag("read_file", path="in.txt"),
        tag("calculator", expression="21*2"),
        tag("write_file", path="out.txt", content="42"),
        "The answer is 42.",
    ])
    run = run_task(gen, double_task(), seed=0)
    assert isinstance(run, TaskRun)
    assert run.success is True and run.steps == 4 and run.malformed_calls == 0 and run.seconds > 0
    # the model saw the tool results: the file content and the calculator's answer
    contents = [m["content"] for m in gen.seen[-1]]
    assert "21" in contents and "42" in contents
    assert {s["function"]["name"] for s in gen.tools} >= {"read_file", "write_file", "run_python"}


def test_agent_that_never_stops_hits_max_steps(tmp_path):
    gen = Recorder([tag("list_files")] * 20)
    run = run_task(gen, double_task(), seed=0)
    assert run.success is False and run.steps == 12
    assert run_task(Recorder([tag("list_files")] * 20), double_task(), seed=0, max_steps=3).steps == 3


def test_malformed_call_is_counted_and_loop_continues(tmp_path):
    gen = Recorder([
        '<tool_call>{"name": "read_file", "arguments": {"path": </tool_call>',  # broken JSON
        tag("delete_everything", path="."),  # unknown tool
        tag("write_file", path="out.txt"),  # missing argument
        tag("write_file", path="out.txt", content="42"),
        "42",
    ])
    run = run_task(gen, double_task(), seed=0)
    assert run.malformed_calls == 3
    assert run.success is True and run.steps == 5
    # each malformed turn got an error message back instead of ending the run
    assert sum(str(m["content"]).startswith("ERROR:") for m in gen.seen[-1]) == 3


def test_check_sees_only_final_sandbox_and_answer(tmp_path):
    seen = {}

    def check(sb, answer):
        seen["files"] = sorted(p.name for p in sb.root.iterdir())
        seen["answer"] = answer
        return True

    task = Task("t-peek", "Write a.txt.", lambda sb: None, check, 2)
    run_task(Recorder([tag("write_file", path="a.txt", content="x"), "done"]), task, seed=0)
    assert seen == {"files": ["a.txt"], "answer": "done"}
