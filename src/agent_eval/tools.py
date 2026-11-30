"""Deterministic tools over invented data, with optional injected faults."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any

import jsonschema

DATA = resources.files("agent_eval") / "data"
MAX_ROWS = 50


class ToolError(Exception):
    """A failure reported back to the model."""


_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.UAdd: operator.pos, ast.USub: operator.neg,
}
_LIMIT = 10**15


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = node.value
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        # Bounding the exponent keeps an expression like 9**9**9 from hanging the run.
        if isinstance(node.op, ast.Pow) and abs(right) > 32:
            raise ToolError("exponent is too large")
        value = _OPERATORS[type(node.op)](left, right)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        value = _OPERATORS[type(node.op)](_evaluate(node.operand))
    else:
        raise ToolError("only numbers and + - * / // % ** are allowed")
    if isinstance(value, complex) or not math.isfinite(value) or abs(value) > _LIMIT:
        raise ToolError("result is out of range")
    return value


def calculator(expression: str) -> dict:
    try:
        return {"result": _evaluate(ast.parse(expression.strip(), mode="eval").body)}
    except ZeroDivisionError:
        raise ToolError("division by zero") from None
    except (SyntaxError, ValueError, OverflowError, RecursionError):
        raise ToolError("could not evaluate the expression") from None


def _documents() -> dict[str, str]:
    return {p.name: p.read_text() for p in sorted((DATA / "documents").iterdir(), key=lambda p: p.name)}


def search_documents(query: str) -> dict:
    """Rank documents by how many of the query words they contain."""
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = []
    for name, text in _documents().items():
        haystack = f"{name} {text}".lower()
        hits = sum(word in haystack for word in words)
        if hits:
            scored.append((-hits, name, text.splitlines()[0]))
    return {"results": [{"name": name, "title": title} for _, name, title in sorted(scored)[:5]]}


def read_document(name: str) -> dict:
    documents = _documents()
    if name not in documents:
        raise ToolError(f"no document named {name!r}; use search_documents to find the exact name")
    return {"name": name, "text": documents[name]}


@lru_cache(maxsize=1)
def _database() -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:", check_same_thread=False)
    connection.executescript((DATA / "seed.sql").read_text())
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    # Enforced by SQLite itself, so no query text can write or attach a file.
    connection.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY)
    return connection


def sql_query(query: str) -> dict:
    connection = _database()
    steps = [0]

    def budget() -> int:
        steps[0] += 1
        return int(steps[0] > 1000)

    connection.set_progress_handler(budget, 1000)
    try:
        cursor = connection.execute(query)
        rows = cursor.fetchmany(MAX_ROWS + 1)
    except (sqlite3.Error, sqlite3.Warning) as error:
        raise ToolError(f"SQL error: {error}") from None
    finally:
        connection.set_progress_handler(None, 0)
    if cursor.description is None:
        raise ToolError("only queries that return rows are allowed")
    columns = [c[0] for c in cursor.description]
    found = [dict(zip(columns, row, strict=True)) for row in rows[:MAX_ROWS]]
    return {"rows": found, "truncated": len(rows) > MAX_ROWS}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable[..., dict]

    def spec(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


def _strings(**properties: str) -> dict:
    return {
        "type": "object",
        "properties": {name: {"type": "string", "description": text} for name, text in properties.items()},
        "required": list(properties),
        "additionalProperties": False,
    }


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool("calculator", "Evaluate an arithmetic expression.",
             _strings(expression="For example (12 + 3) * 4"), calculator),
        Tool("search_documents", "Find company documents by keywords. Returns document names and titles.",
             _strings(query="Words to look for"), search_documents),
        Tool("read_document", "Read the full text of one document.",
             _strings(name="Exact document name from search_documents"), read_document),
        Tool("sql_query",
             "Run a read-only SQLite query. Tables: departments(id, name, floor), "
             "employees(id, name, department_id, salary, hired_year), products(id, name, unit_price, stock), "
             "orders(id, product_id, quantity, month, status). month looks like '2024-03'; "
             "status is shipped, pending or cancelled.",
             _strings(query="A single SELECT statement"), sql_query),
    ]
}


@dataclass
class Outcome:
    valid: bool  # the call named an offered tool with arguments matching its schema
    result: dict


class Toolbox:
    """The tools offered for one task attempt, including any planned faults."""

    def __init__(self, names: list[str], faults: list[Any] = ()):
        self.tools = {name: TOOLS[name] for name in names}
        self.faults = list(faults)
        self.calls: dict[str, int] = {}

    def specs(self) -> list[dict]:
        return [tool.spec() for tool in self.tools.values()]

    def call(self, name: str, arguments: str) -> Outcome:
        tool = self.tools.get(name)
        if tool is None:
            return Outcome(False, {"error": f"unknown tool {name!r}"})
        try:
            parsed = json.loads(arguments)
            jsonschema.validate(parsed, tool.parameters)
        except (json.JSONDecodeError, TypeError, RecursionError):
            return Outcome(False, {"error": "arguments are not valid JSON"})
        except jsonschema.ValidationError as error:
            return Outcome(False, {"error": f"invalid arguments: {error.message}"})
        self.calls[name] = number = self.calls.get(name, 0) + 1
        for fault in self.faults:
            if fault.tool == name and (fault.times is None or number <= fault.times):
                return Outcome(True, {"error": fault.error})
        try:
            return Outcome(True, tool.run(**parsed))
        except ToolError as error:
            return Outcome(True, {"error": str(error)})
