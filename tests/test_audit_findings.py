"""Regression tests for defects found in the November 2026 audit."""

import json
import subprocess
from pathlib import Path

import httpx
import pytest
import yaml

from agent_eval.agent import run_task
from agent_eval.client import ChatClient, Reply
from agent_eval.tasks import load_tasks

ROOT = Path(__file__).resolve().parents[1]
TASK = next(t for t in load_tasks(ROOT / "tasks") if t.id == "dl10")


def calculator_call():
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": "calculator", "arguments": json.dumps({"expression": "6 * 7"})},
    }


class ScriptedModel:
    """Asks for the calculator once, then answers."""

    def __init__(self):
        self.requests = []

    def chat(self, messages, tools=None, **options):
        self.requests.append([dict(m) for m in messages])
        if len(self.requests) == 1:
            return Reply("", [calculator_call()], "tool_calls", 1, 1, 0.0)
        return Reply("ANSWER: 42", [], "stop", 1, 1, 0.0)


def test_tool_arguments_are_parsed_before_the_tool_runs():
    trace = run_task(ScriptedModel(), TASK)
    assert trace.calls[0].result == {"result": 42}


def test_tool_results_are_returned_to_the_model():
    model = ScriptedModel()
    run_task(model, TASK)
    assert len(model.requests) == 2
    assert model.requests[1][-1]["role"] == "tool"


@pytest.mark.parametrize("base_url", ["http://localhost:8080/v1", "https://api.openai.com/v1"])
def test_configured_base_url_does_not_duplicate_v1(base_url):
    seen = []

    def handle(request):
        seen.append(str(request.url))
        raise httpx.ConnectError("stop before the network", request=request)

    client = ChatClient(base_url)
    client.client = httpx.Client(base_url=client.client.base_url, transport=httpx.MockTransport(handle))
    with pytest.raises(httpx.ConnectError):
        client.chat([{"role": "user", "content": "hi"}])
    assert seen == [f"{base_url}/chat/completions"]


def test_ci_workflow_is_valid_yaml():
    yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())


@pytest.mark.parametrize("path", [
    "src/agent_eval/data/seed.sql", "src/agent_eval/data/documents/leave-policy.txt", "results/main.sqlite",
])
def test_files_needed_by_a_clean_clone_are_not_ignored(path):
    result = subprocess.run(["git", "check-ignore", "--no-index", "-q", path], cwd=ROOT)
    assert result.returncode == 1, f"{path} is matched by .gitignore"
