import json

import pytest

from agent_eval.tasks import Fault
from agent_eval.tools import TOOLS, Toolbox


def call(tool, faults=(), **arguments):
    return Toolbox(list(TOOLS), faults).call(tool, json.dumps(arguments))


@pytest.mark.parametrize("expression, value", [
    ("2 + 3 * 4", 14), ("(1 - 5) / 2", -2.0), ("7 // 2", 3), ("7 % 4", 3), ("2 ** 10", 1024), ("-3 + +1", -2),
])
def test_calculator(expression, value):
    assert call("calculator", expression=expression).result == {"result": value}


@pytest.mark.parametrize("expression", [
    "1/0", "5 % 0", "9**9**9", "((((10**32)**32)**32)**32)", "1e308*10", "(-8)**0.5", "True + 1", "abs(-1)",
    "__import__('os')", "a + 1", "[1] * 10**9", "'x' * 5", "", "1;2", "(" * 5000,
])
def test_calculator_refuses(expression):
    assert "error" in call("calculator", expression=expression).result


@pytest.mark.parametrize("query", [
    "DELETE FROM employees",
    "UPDATE employees SET salary = 0",
    "DROP TABLE employees",
    "INSERT INTO departments VALUES (9, 'x', 1)",
    "CREATE TABLE t (x)",
    "ATTACH DATABASE '/tmp/x' AS other",
    "PRAGMA writable_schema = ON",
    "WITH x AS (SELECT 1) DELETE FROM employees",
    "SELECT 1; DROP TABLE employees",
    "/* comment */ DELETE FROM employees",
    "SELECT * FROM missing_table",
    "SELECT load_extension('x')",
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c",
])
def test_database_cannot_be_changed_or_hung(query):
    assert "error" in call("sql_query", query=query).result
    count = call("sql_query", query="SELECT count(*) AS n, sum(salary) AS s FROM employees").result
    assert count["rows"] == [{"n": 12, "s": 1112000}]


def test_large_results_are_truncated():
    result = call("sql_query", query="SELECT * FROM employees a, employees b").result
    assert len(result["rows"]) == 50 and result["truncated"]


def test_search_then_read():
    names = [r["name"] for r in call("search_documents", query="forklift speed").result["results"]]
    assert names[0] == "warehouse-safety.txt"
    assert "8 km/h" in call("read_document", name=names[0]).result["text"]
    assert call("search_documents", query="zzzz").result == {"results": []}
    assert call("search_documents", query="!!!").result == {"results": []}


@pytest.mark.parametrize("name", ["../seed.sql", "/etc/passwd", "documents/leave-policy.txt", ""])
def test_only_listed_documents_can_be_read(name):
    assert "no document named" in call("read_document", name=name).result["error"]


@pytest.mark.parametrize("tool, arguments", [
    ("calculator", "not json"),
    ("calculator", "[]"),
    ("calculator", "{}"),
    ("calculator", '{"expression": 5}'),
    ("calculator", '{"expression": "1", "extra": "x"}'),
    ("delete_everything", "{}"),
    ("calculator", {"expression": "1"}),  # not a JSON string
    ("calculator", "[" * 100000),
])
def test_invalid_calls_are_reported_to_the_model(tool, arguments):
    outcome = Toolbox(["calculator"]).call(tool, arguments)
    assert not outcome.valid and outcome.result["error"]


def test_tools_not_offered_cannot_be_called():
    assert not Toolbox(["calculator"]).call("sql_query", '{"query": "SELECT 1"}').valid


def test_faults_apply_the_planned_number_of_times():
    twice = Toolbox(["calculator"], [Fault(tool="calculator", error="busy", times=2)])
    results = [twice.call("calculator", '{"expression": "1"}').result for _ in range(3)]
    assert results == [{"error": "busy"}, {"error": "busy"}, {"result": 1}]
    always = Toolbox(["calculator"], [Fault(tool="calculator", error="gone", times=None)])
    assert all(always.call("calculator", '{"expression": "1"}').result == {"error": "gone"} for _ in range(5))
