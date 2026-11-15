"""The agent loop: a Generator works one Task in a fresh sandbox, one model turn per step."""

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from farabi.eval.sandbox.tasks import Task
from farabi.eval.sandbox.tools import Sandbox
from farabi.eval.types import Generator

MAX_NEW_TOKENS = 512
SYSTEM_PROMPT = (
    "You are an agent working in a sandboxed directory. Use the tools to do the task. Call tools as "
    "needed; when the task is done, reply with your final answer and no tool call."
)
MALFORMED_REPLY = "ERROR: malformed tool call (the call must be JSON with a string name and an arguments object)"


@dataclass
class TaskRun:
    success: bool
    steps: int
    malformed_calls: int
    seconds: float


def run_task(gen: Generator, task: Task, seed: int, max_steps: int = 12) -> TaskRun:
    """Run the task until the model replies without a tool call, or max_steps turns pass.

    A turn whose output had an unparseable call, or a call that does not fit the tool schemas
    (unknown tool, missing or wrong arguments), adds to malformed_calls and gets an ERROR reply;
    the run goes on. Reaching max_steps without a final reply is a failure.
    """
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="farabi-sandbox-") as tmp:
        sb = Sandbox(Path(tmp))
        task.setup(sb)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task.prompt}]
        malformed, answer, steps = 0, None, 0
        while steps < max_steps and answer is None:
            steps += 1
            r = gen.generate(messages, sb.schemas(), MAX_NEW_TOKENS, seed)
            messages.append({"role": "assistant", "content": r.text})
            if not r.tool_calls and not r.malformed:
                answer = r.text
                continue
            if r.malformed:
                malformed += 1
                messages.append({"role": "tool", "name": "error", "content": MALFORMED_REPLY})
            for call in r.tool_calls:
                bad = sb.invalid(call)
                malformed += bad is not None
                messages.append({"role": "tool", "name": call.name, "content": bad or sb.call(call)})
        success = answer is not None and task.check(sb, answer)
    return TaskRun(success, steps, malformed, time.perf_counter() - start)
