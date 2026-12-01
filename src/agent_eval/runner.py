"""Runs every task on every model, one local server at a time."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import httpx

from .agent import SYSTEM, run_task
from .client import ChatClient
from .config import Config, Paths, server_command
from .scoring import score
from .server import (
    PowerMeter,
    gpu_memory_mib,
    new_alias,
    nvidia_smi,
    port_is_free,
    start_server,
    stop_server,
    wait_healthy,
)
from .store import Store
from .tasks import Task


class Runner:
    def __init__(self, config: Config, paths: Paths, tasks: list[Task], store: Store, work: Path, root: Path):
        self.config, self.paths, self.tasks, self.store, self.work, self.root = (
            config, paths, tasks, store, work, root)
        self.url = f"http://127.0.0.1:{config.settings.port}"

    def log(self, message: str) -> None:
        line = f"{datetime.now():%H:%M:%S} {message}"
        print(line, flush=True)
        with (self.work / "run.log").open("a") as handle:
            handle.write(line + "\n")

    def preflight(self) -> None:
        """Never share the GPU or a port with something the user is running."""
        self.require_free_port()
        used, limit = gpu_memory_mib(), self.config.settings.gpu_idle_limit_mib
        if used > limit:
            raise SystemExit(f"GPU memory in use is {used} MiB (limit {limit}). Free the GPU and try again.")

    def require_free_port(self) -> None:
        if not port_is_free(self.config.settings.port):
            raise SystemExit(f"Something is already listening on {self.url}. Stop it or change the port.")

    def wait_for_gpu_release(self) -> None:
        deadline = time.monotonic() + 60
        while gpu_memory_mib() > self.config.settings.gpu_idle_limit_mib:
            if time.monotonic() > deadline:
                raise SystemExit("GPU memory was not released; something else is using the GPU.")
            time.sleep(1)

    def fingerprint(self) -> str:
        """Changes whenever tasks, prompts or settings do, so old results are never mixed in."""
        content = json.dumps([self.config.settings.model_dump(), SYSTEM,
                              [t.model_dump() for t in self.tasks]], sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def sha256(self, path: str) -> str:
        cache_path = self.work.parent / "hashes.json"
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        stat = Path(path).stat()
        key = f"{path}:{stat.st_size}:{stat.st_mtime_ns}"
        if key not in cache:
            self.log(f"hashing {Path(path).name}")
            with open(path, "rb") as handle:
                cache[key] = hashlib.file_digest(handle, "sha256").hexdigest()
            cache_path.write_text(json.dumps(cache, indent=1))
        return cache[key]

    def record_environment(self) -> None:
        previous = self.store.get("fingerprint")
        if previous not in (None, self.fingerprint()):
            raise SystemExit("Tasks or settings changed since this run began. Use a new --run-id.")

        def git(*args: str) -> str:
            return subprocess.run(["git", *args], capture_output=True, text=True, cwd=self.root).stdout.strip()

        gpu, driver, memory = nvidia_smi("name,driver_version,memory.total")
        self.store.set("fingerprint", self.fingerprint())
        self.store.set("settings", self.config.settings.model_dump())
        current = {
            "started": datetime.now(UTC).isoformat(timespec="seconds"),
            # The run writes under results/, so that folder does not count as a change to the code.
            "git_commit": git("rev-parse", "HEAD"),
            "git_uncommitted_changes": bool(git("status", "--porcelain", "--", ".", ":(exclude)results")),
            "gpu": gpu, "gpu_memory_mib": int(memory), "driver": driver, "platform": platform.platform(),
            "python": platform.python_version(),
            "packages": {name: version(name) for name in ("httpx", "pydantic", "jsonschema")},
        }
        # The first session's conditions are kept; later ones are added beside them, never over them.
        if self.store.get("environment") is None:
            self.store.set("environment", current)
        else:
            self.store.set("resumed", [*self.store.get("resumed", []), current])

    def model_info(self, name: str) -> dict:
        model = self.config.models[name]
        binary = self.paths.expand(model.binary)
        output = subprocess.run([binary, "--version"], capture_output=True, text=True)
        found = re.search(r"^version:.*$", output.stdout + output.stderr, re.MULTILINE)
        files = [self.paths.expand(f) for f in (model.file, model.draft) if f]
        return {
            "llama_server": found.group(0) if found else "unknown",
            "command": server_command(model, self.config.settings),  # keeps {placeholders}
            "files": [{"name": Path(f).name, "bytes": Path(f).stat().st_size, "sha256": self.sha256(f)}
                      for f in files],
        }

    def attempt(self, client: ChatClient, name: str, task: Task, repeat: int) -> None:
        settings = self.config.settings
        with PowerMeter() as power:
            trace = run_task(client, task, max_steps=settings.max_steps, timeout_s=settings.task_timeout_s,
                             max_tokens=settings.max_tokens, temperature=settings.temperature, seed=repeat)
        result = score(task, trace)
        self.store.add_result({
            "model": name, "task_id": task.id, "repeat": repeat, "category": task.category, "split": task.split,
            "status": trace.status, **result, "steps": trace.steps, "seconds": round(trace.seconds, 3),
            "prompt_tokens": trace.prompt_tokens, "completion_tokens": trace.completion_tokens,
            "energy_wh": round(power.watt_hours, 5), "error": trace.error, "trace": trace.to_json(),
        })
        self.log(f"  {task.id} r{repeat} {trace.status:12} {'ok' if result['success'] else 'wrong':5} "
                 f"{trace.seconds:5.1f}s {result['calls']} calls")

    def run(self, names: list[str], repeats: int, limit: int | None = None) -> list[str]:
        """Returns the models that could not be run."""
        self.work.mkdir(parents=True, exist_ok=True)
        self.preflight()
        self.record_environment()
        tasks = self.tasks[:limit] if limit else self.tasks
        # What a complete run contains, so that the report can refuse a partial one.
        planned = self.store.get("planned", {"tasks": [], "repeats": 0, "models": []})
        self.store.set("planned", {
            "tasks": sorted({*planned["tasks"], *(t.id for t in tasks)}),
            "repeats": max(planned["repeats"], repeats),
            "models": list(dict.fromkeys([*planned["models"], *names])),
        })
        failed = []
        for name in names:
            model = self.config.models[name]
            done = self.store.done()
            todo = [(t, r) for r in range(1, repeats + 1) for t in tasks if (name, t.id, r) not in done]
            if not todo:
                continue
            self.log(f"{name}: {len(todo)} attempts")
            missing = [f for f in (model.binary, model.file, model.draft)
                       if f and not Path(self.paths.expand(f)).is_file()]
            if missing:
                self.log(f"  skipped, file not found: {Path(self.paths.expand(missing[0])).name}")
                failed.append(name)
                continue
            info = self.model_info(name)
            process = client = None
            try:
                self.require_free_port()
                alias = new_alias()
                command = server_command(model, self.config.settings, self.paths.expand)
                process = start_server([*command, "--alias", alias], self.work / f"{name}.server.log")
                load_s = wait_healthy(process, self.url, alias)
                self.store.add_model(name, model.label, round(load_s, 1), info)
                client = ChatClient(f"{self.url}/v1", cache_prompt=False)
                client.chat([{"role": "user", "content": "Reply with the single word: ready"}], max_tokens=8)
                for task, repeat in todo:
                    self.attempt(client, name, task, repeat)
                    if process.poll() is not None:
                        raise RuntimeError(f"server exited with code {process.returncode}")
            except (RuntimeError, httpx.HTTPError) as error:
                self.log(f"  {name} stopped: {error}")
                failed.append(name)
            finally:
                if client:
                    client.close()
                if process:
                    stop_server(process)
                self.wait_for_gpu_release()
        return failed
