"""Run settings and models (committed), and machine-specific paths (not committed)."""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Settings(Strict):
    port: int
    repeats: int = Field(ge=1)
    context: int
    max_steps: int
    task_timeout_s: float
    max_tokens: int
    temperature: float
    gpu_idle_limit_mib: int


class Model(Strict):
    label: str
    binary: str
    file: str
    draft: str = ""
    spec_type: str = ""
    draft_max: int = 0
    args: list[str] = Field(default_factory=list)


class RouterConfig(Strict):
    rules: dict[str, str]  # task category -> model, written before any results
    fallback: list[str]  # tried in order when the chosen model gives no answer


class Config(Strict):
    settings: Settings
    models: dict[str, Model]
    router: RouterConfig

    def check(self) -> Config:
        named = set(self.router.rules.values()) | set(self.router.fallback)
        if not named <= set(self.models):
            raise ValueError(f"router names unknown models: {sorted(named - set(self.models))}")
        return self


def load_config(path: Path) -> Config:
    return Config(**tomllib.loads(path.read_text())).check()


class Paths:
    """Expands {name} placeholders from the local paths file."""

    def __init__(self, path: Path):
        if not path.exists():
            raise SystemExit(f"{path} not found. Copy config/paths.example.toml and edit it.")
        self.values = {k: str(Path(v).expanduser()) for k, v in tomllib.loads(path.read_text()).items()}

    def expand(self, text: str) -> str:
        return text.format_map(self.values) if "{" in text and not text.startswith('{"') else text


def server_command(model: Model, settings: Settings, expand=lambda text: text) -> list[str]:
    command = [
        expand(model.binary), "--host", "127.0.0.1", "--port", str(settings.port),
        "-m", expand(model.file), "-c", str(settings.context), "-np", "1",
        "-ngl", "99", "--flash-attn", "on", "--jinja", "--fit", "off", "--cache-ram", "0", "--no-webui",
    ]
    if model.draft:
        command += ["--spec-type", model.spec_type, "--spec-draft-model", expand(model.draft),
                    "--spec-draft-n-max", str(model.draft_max), "--spec-draft-ngl", "99"]
    return command + [expand(a) for a in model.args]
