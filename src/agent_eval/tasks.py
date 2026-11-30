"""Task definitions, validated when loaded."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .tools import TOOLS

Category = Literal["data_lookup", "multi_step", "error_recovery"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Fault(Strict):
    tool: str
    error: str
    times: int | None = 1  # None: the tool never works


class Expected(Strict):
    type: Literal["number", "text", "list"]
    value: float | str | list[str]
    tolerance: float = 0.0
    also: list[str] = Field(default_factory=list)  # other accepted wordings for text answers

    @model_validator(mode="after")
    def value_matches_type(self):
        kinds = {"number": float, "text": str, "list": list}
        if not isinstance(self.value, kinds[self.type]):
            raise ValueError(f"value does not match type {self.type!r}")
        return self


class Step(Strict):
    tool: str
    arguments: dict[str, str]


class Task(Strict):
    id: str
    category: Category
    split: Literal["train", "test"]
    prompt: str
    tools: list[str]
    required_tools: list[str]  # tools a grounded answer cannot do without
    expected: Expected
    faults: list[Fault] = Field(default_factory=list)
    solution: list[Step]  # a reference path, executed by the tests

    @model_validator(mode="after")
    def tools_exist(self):
        unknown = set(self.tools) - set(TOOLS)
        if unknown:
            raise ValueError(f"unknown tools: {sorted(unknown)}")
        used = set(self.required_tools) | {s.tool for s in self.solution} | {f.tool for f in self.faults}
        if not used <= set(self.tools):
            raise ValueError("required, solution and fault tools must all be offered")
        return self


def load_tasks(directory: Path) -> list[Task]:
    tasks = [Task(**entry) for path in sorted(directory.glob("*.yaml"))
             for entry in yaml.safe_load(path.read_text())]
    ids = [t.id for t in tasks]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate task ids: {sorted(duplicates)}")
    return tasks
