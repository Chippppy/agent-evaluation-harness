"""Every task is proven solvable: its reference solution runs through the real tools."""

import json
import re
from pathlib import Path

import pytest

from agent_eval.tasks import load_tasks
from agent_eval.tools import DATA, Toolbox

ROOT = Path(__file__).resolve().parents[1]
TASKS = load_tasks(ROOT / "tasks")


def run_solution(task):
    toolbox = Toolbox(task.tools, task.faults)
    outcomes = [toolbox.call(step.tool, json.dumps(step.arguments)) for step in task.solution]
    assert all(o.valid for o in outcomes), outcomes
    return [o.result for o in outcomes]


def numbers(value) -> list[float]:
    return [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", json.dumps(value)))]


def test_catalogue_shape():
    categories = [t.category for t in TASKS]
    for category in ("data_lookup", "multi_step", "error_recovery"):
        assert categories.count(category) == 10
        assert sum(t.split == "train" for t in TASKS if t.category == category) == 5
    assert len({t.prompt for t in TASKS}) == len(TASKS)


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_reference_solution_supports_the_expected_answer(task):
    results = run_solution(task)
    last, expected = results[-1], task.expected
    assert set(task.required_tools) <= {s.tool for s in task.solution}
    if expected.value == "undefined":
        assert last == {"error": "division by zero"}
    elif expected.value == "not found":
        assert last in ({"rows": [], "truncated": False},) or "results" in last
    elif expected.type == "number":
        assert "error" not in last
        assert any(abs(n - expected.value) <= expected.tolerance + 1e-9 for n in numbers(last)), last
    elif expected.type == "list":
        assert sorted(row["name"] for row in last["rows"]) == sorted(expected.value)
    else:
        assert expected.value.lower() in json.dumps(last).lower()


@pytest.mark.parametrize("task", [t for t in TASKS if t.faults], ids=lambda t: t.id)
def test_planned_faults_actually_occur(task):
    results = run_solution(task)
    errors = [f.error for f in task.faults]
    assert any(r.get("error") in errors for r in results)


def test_answers_that_need_a_comparison_are_correct():
    ratios = {}
    for path in (DATA / "documents").iterdir():
        if path.name.endswith("2023.txt"):
            text = path.read_text()
            revenue = int(re.search(r"Revenue for 2023 was ([\d,]+)", text)[1].replace(",", ""))
            ratios[text.split(" - ")[0]] = revenue / int(re.search(r"Headcount at year end: (\d+)", text)[1])
    assert max(ratios, key=ratios.get) == next(t for t in TASKS if t.id == "ms03").expected.value


def test_not_found_subjects_really_are_absent():
    corpus = "".join(p.read_text() for p in (DATA / "documents").iterdir()) + (DATA / "seed.sql").read_text()
    assert "Ironbark" not in corpus
    assert "Zed Quill" not in corpus
