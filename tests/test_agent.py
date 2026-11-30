import json
from pathlib import Path

import httpx
import pytest

from agent_eval.agent import run_task
from agent_eval.client import ChatClient, Reply
from agent_eval.scoring import final_answer, matches, score
from agent_eval.tasks import Expected, load_tasks

TASKS = {t.id: t for t in load_tasks(Path(__file__).resolve().parents[1] / "tasks")}


def tool_call(name="calculator", arguments='{"expression": "4817*2963"}', call_id="c1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def reply(content="", calls=(), finish="stop"):
    return Reply(content, list(calls), finish, 10, 5, 0.1)


class Scripted:
    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def chat(self, messages, tools=None, **options):
        self.requests.append(json.loads(json.dumps(messages)))
        item = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(item, Exception):
            raise item
        return item


def test_tool_results_return_to_the_model_and_the_answer_is_scored():
    model = Scripted(reply(calls=[tool_call()]), reply("The product is 14272771.\nANSWER: 14,272,771"))
    trace = run_task(model, TASKS["dl10"])
    assert trace.calls[0].result == {"result": 14272771}
    last = model.requests[1][-1]
    assert last["role"] == "tool" and last["tool_call_id"] == "c1" and json.loads(last["content"])["result"]
    assert model.requests[1][-2]["tool_calls"]
    assert (trace.status, trace.steps, trace.completion_tokens) == ("answered", 2, 10)
    assert score(TASKS["dl10"], trace) == {
        "answer": "14,272,771", "success": 1, "grounded_success": 1, "formatted": 1, "calls": 1, "valid_calls": 1}


def test_a_right_answer_without_the_required_tool_is_not_grounded():
    trace = run_task(Scripted(reply("ANSWER: 14272771")), TASKS["dl10"])
    result = score(TASKS["dl10"], trace)
    assert (result["success"], result["grounded_success"]) == (1, 0)


def test_several_calls_in_one_turn_and_invalid_ones():
    calls = [tool_call(call_id="a"), tool_call("nope", "{}", "b"), tool_call(arguments="{", call_id="c")]
    model = Scripted(reply(calls=calls), reply("ANSWER: 0"))
    trace = run_task(model, TASKS["dl10"])
    assert [c.valid for c in trace.calls] == [True, False, False]
    assert [m["tool_call_id"] for m in model.requests[1] if m["role"] == "tool"] == ["a", "b", "c"]
    assert score(TASKS["dl10"], trace)["valid_calls"] == 1


def test_step_limit():
    trace = run_task(Scripted(reply(calls=[tool_call()])), TASKS["dl10"], max_steps=3)
    assert (trace.status, trace.steps, len(trace.calls)) == ("step_limit", 3, 3)
    assert score(TASKS["dl10"], trace)["success"] == 0


@pytest.mark.parametrize("failure, status", [
    (httpx.ReadTimeout("slow"), "timeout"),
    (httpx.ConnectError("down"), "error"),
    (ValueError("malformed server reply"), "error"),
])
def test_model_failures_are_recorded(failure, status):
    assert run_task(Scripted(failure), TASKS["dl10"]).status == status


def test_task_deadline_and_truncation():
    assert run_task(Scripted(reply("x")), TASKS["dl10"], timeout_s=0).status == "timeout"
    cut = run_task(Scripted(reply("ANSWER: 14272771", finish="length")), TASKS["dl10"])
    assert cut.status == "token_limit" and score(TASKS["dl10"], cut)["success"] == 0


@pytest.mark.parametrize("text, answer", [
    ("ANSWER: 42", "42"),
    ("**ANSWER: 42**", "42"),
    ("answer : Tom Okafor", "Tom Okafor"),
    ("ANSWER: 1\nmore\nANSWER: 2", "2"),
    ("The answer: 42", None),
    ("42", None),
])
def test_final_answer(text, answer):
    assert final_answer(text) == answer


@pytest.mark.parametrize("answer, expected, correct", [
    ("1,250", dict(type="number", value=1250.0), True),
    ("$34.", dict(type="number", value=34.0), True),
    ("16.1%", dict(type="number", value=16.1, tolerance=0.05), True),
    ("16.2", dict(type="number", value=16.1, tolerance=0.05), False),
    ("about 34", dict(type="number", value=34.0), False),
    ("34 or 35", dict(type="number", value=34.0), False),
    ("tom okafor.", dict(type="text", value="Tom Okafor"), True),
    ("Tom Okafor or Mei Lindqvist", dict(type="text", value="Tom Okafor"), False),
    ("Saltbush", dict(type="text", value="Saltbush Robotics", also=["Saltbush"]), True),
    ("B; a", dict(type="list", value=["a", "b"]), True),
    ("a", dict(type="list", value=["a", "b"]), False),
    ("a; b; c", dict(type="list", value=["a", "b"]), False),
    (None, dict(type="text", value="x"), False),
])
def test_matching(answer, expected, correct):
    assert matches(answer, Expected(**expected)) is correct


@pytest.mark.parametrize("base", ["http://127.0.0.1:8099/v1", "http://127.0.0.1:8099/v1/"])
def test_client_builds_the_endpoint_once_and_sends_tools(base):
    seen = []

    def handle(request):
        seen.append((str(request.url), json.loads(request.content), request.headers.get("authorization")))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": None, "tool_calls": [tool_call()]}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4}})

    client = ChatClient(base, api_key="k", cache_prompt=False)
    client.client = httpx.Client(base_url=client.client.base_url, headers=client.client.headers,
                                 transport=httpx.MockTransport(handle))
    result = client.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}], seed=2)
    url, body, auth = seen[0]
    assert url == "http://127.0.0.1:8099/v1/chat/completions"
    assert body["tool_choice"] == "auto" and body["seed"] == 2 and body["cache_prompt"] is False
    assert auth == "Bearer k"
    assert result.content == "" and result.completion_tokens == 4 and result.tool_calls


@pytest.mark.parametrize("response", [
    httpx.Response(500, text="boom"),
    httpx.Response(200, json={"choices": []}),
    httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]}),  # no token usage
    httpx.Response(200, text="not json"),
    httpx.Response(200, json=[1]),
    httpx.Response(200, json={"choices": [{"message": None}], "usage": {}}),
    httpx.Response(200, json={"choices": [{"message": {"tool_calls": ["x"]}}],
                              "usage": {"prompt_tokens": 1, "completion_tokens": 1}}),
])
def test_bad_server_replies_become_recorded_errors(response):
    client = ChatClient("http://127.0.0.1:1/v1")
    client.client = httpx.Client(base_url=client.client.base_url, transport=httpx.MockTransport(lambda r: response))
    trace = run_task(client, TASKS["dl10"])
    assert trace.status == "error" and trace.error
