"""The tool-calling loop."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

import httpx

from .tasks import Task
from .tools import Toolbox

SYSTEM = (
    "You answer questions about a company using the tools provided. Look facts up; do not guess. "
    "If a tool fails, read the error and try again or use another tool. "
    "When you are done, end your reply with exactly one line in the format: ANSWER: <answer>. "
    "Give numbers without units or commas. Separate list items with semicolons."
)


@dataclass
class Call:
    tool: str
    arguments: str
    valid: bool
    result: dict


@dataclass
class Trace:
    status: str = "answered"  # answered, step_limit, timeout, token_limit or error
    answer_text: str = ""
    calls: list[Call] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    error: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self))


def run_task(model, task: Task, *, max_steps: int = 8, timeout_s: float = 180.0, **options) -> Trace:
    """Let the model call tools until it replies without calling any, or runs out of budget."""
    toolbox = Toolbox(task.tools, task.faults)
    trace = Trace(messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": task.prompt}])
    start = time.monotonic()
    while True:
        remaining = timeout_s - (time.monotonic() - start)
        if remaining <= 0:
            trace.status = "timeout"
            break
        if trace.steps >= max_steps:
            trace.status = "step_limit"
            break
        try:
            reply = model.chat(trace.messages, tools=toolbox.specs(), timeout=remaining, **options)
        except httpx.TimeoutException:
            trace.status = "timeout"
            break
        except (httpx.HTTPError, ValueError) as error:
            trace.status, trace.error = "error", f"{type(error).__name__}: {error}"[:300]
            break
        trace.steps += 1
        trace.prompt_tokens += reply.prompt_tokens
        trace.completion_tokens += reply.completion_tokens
        assistant = {"role": "assistant", "content": reply.content}
        if reply.tool_calls:
            assistant["tool_calls"] = reply.tool_calls
        trace.messages.append(assistant)
        if not reply.tool_calls:
            trace.answer_text = reply.content
            if reply.finish_reason == "length":
                trace.status = "token_limit"
            break
        for number, call in enumerate(reply.tool_calls):
            function = call.get("function") or {}
            name, arguments = str(function.get("name")), function.get("arguments") or "{}"
            outcome = toolbox.call(name, arguments)
            trace.calls.append(Call(name, arguments, outcome.valid, outcome.result))
            trace.messages.append({"role": "tool", "tool_call_id": call.get("id") or f"call_{number}",
                                   "content": json.dumps(outcome.result)})
    trace.seconds = time.monotonic() - start
    return trace
