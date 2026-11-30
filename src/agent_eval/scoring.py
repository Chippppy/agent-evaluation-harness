"""Scoring: the final answer, and how the tools were used to reach it."""

from __future__ import annotations

import re

from .agent import Trace
from .tasks import Expected, Task

ANSWER = re.compile(r"^[\s*>#-]*ANSWER\s*:\s*(.*?)\s*$", re.IGNORECASE | re.MULTILINE)


def final_answer(text: str) -> str | None:
    matches = ANSWER.findall(text)
    return matches[-1].strip().strip("*`").strip() if matches else None


def normalise(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split())


def matches(answer: str | None, expected: Expected) -> bool:
    if answer is None:
        return False
    if expected.type == "number":
        cleaned = answer.replace(",", "").replace("$", "").rstrip("%. ")
        try:
            return abs(float(cleaned) - expected.value) <= expected.tolerance + 1e-9
        except ValueError:
            return False
    if expected.type == "list":
        given = [normalise(item) for item in answer.split(";") if normalise(item)]
        return sorted(given) == sorted(normalise(item) for item in expected.value)
    return normalise(answer) in {normalise(v) for v in [expected.value, *expected.also]}


def score(task: Task, trace: Trace) -> dict:
    answer = final_answer(trace.answer_text)
    success = trace.status == "answered" and matches(answer, task.expected)
    # A tool counts as used once it has been called correctly, even if it then failed.
    used = {c.tool for c in trace.calls if c.valid}
    valid = sum(c.valid for c in trace.calls)
    return {
        "answer": answer,
        "success": int(success),
        "grounded_success": int(success and set(task.required_tools) <= used),
        "formatted": int(answer is not None),
        "calls": len(trace.calls),
        "valid_calls": valid,
    }
