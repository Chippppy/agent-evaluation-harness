"""Run and report end to end, against a fake server and a fake nvidia-smi."""

import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from agent_eval.config import Paths, load_config
from agent_eval.report import task_interval, write_report
from agent_eval.runner import Runner
from agent_eval.store import Store
from agent_eval.tasks import load_tasks

ROOT = Path(__file__).resolve().parents[1]
FAKE = ROOT / "tests/fake_llama_server.py"


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text("intro\n<!-- results:start -->\nold\n<!-- results:end -->\noutro\n")
    gpu = tmp_path / "gpu_used"
    gpu.write_text("300")
    smi = tmp_path / "bin/nvidia-smi"
    smi.parent.mkdir()
    smi.write_text(f"""#!{sys.executable}
import sys
q = sys.argv[1]
print("Fake GPU, 1.0, 32000" if "name" in q else "100.0" if "power" in q else open({str(gpu)!r}).read())
""")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{smi.parent}:/usr/bin:/bin")
    (tmp_path / "model.gguf").write_bytes(b"x")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    model = 'binary = "{fake}"\nfile = "{here}/model.gguf"\n'
    config = f"""
[settings]
port = {port}
repeats = 2
context = 4096
max_steps = 8
task_timeout_s = 30
max_tokens = 100
temperature = 0.5
gpu_idle_limit_mib = 1000
[router]
fallback = ["good", "bad"]
[router.rules]
data_lookup = "bad"
multi_step = "good"
error_recovery = "good"
[models.good]
label = "Good"
{model}
[models.bad]
label = "Bad"
args = ["--wrong"]
{model}
[models.broken]
label = "Broken"
args = ["--fail"]
{model}
"""
    (tmp_path / "config.toml").write_text(config)
    server = tmp_path / "llama-server"  # runs the fake under the interpreter that has the dependencies
    server.write_text(f"#!{sys.executable}\nimport runpy\nrunpy.run_path({str(FAKE)!r}, run_name='__main__')\n")
    server.chmod(0o755)
    (tmp_path / "paths.toml").write_text(f'fake = "{server}"\nhere = "{tmp_path}"\n')
    shutil.copytree(ROOT / "tasks", tmp_path / "tasks")

    def make(database="results/r1.sqlite"):
        loaded = load_config(tmp_path / "config.toml")
        store = Store(tmp_path / database)
        runner = Runner(loaded, Paths(tmp_path / "paths.toml"), load_tasks(tmp_path / "tasks"), store,
                        tmp_path / "results/work/r1", tmp_path)
        return runner, store, loaded

    return tmp_path, make, gpu


def test_full_run_then_report(project):
    root, make, _ = project
    runner, store, config = make()
    assert runner.run(["good", "bad", "broken"], 2) == ["broken"]
    results = store.results()
    good = [r for r in results if r["model"] == "good"]
    assert len(good) == 60 and all(r["success"] and r["grounded_success"] for r in good), \
        {r["task_id"]: r["answer"] for r in good if not r["grounded_success"]}
    assert not any(r["success"] for r in results if r["model"] == "bad")
    assert all(r["energy_wh"] > 0 for r in good)
    store.close()
    stored = (root / "results/r1.sqlite").read_bytes()
    assert str(root).encode() not in stored and b"/home/" not in stored

    database = root / "results/r1.sqlite"
    write_report(config, database, root)
    first = (root / "docs/results.md").read_text()
    assert "Learned router" in first and "Best possible" in first and "30/30" in first
    assert "Configured but not measured: Broken." in first
    assert "| Rules router | 20/30 |" in first  # its data_lookup choice is the model that is always wrong
    assert "| Learned router | 30/30 |" in first
    readme = (root / "README.md").read_text()
    assert readme.startswith("intro") and readme.endswith("outro\n") and "old" not in readme
    write_report(config, database, root)
    assert (root / "docs/results.md").read_text() == first  # reproducible


def test_the_run_records_whether_the_code_was_committed(project):
    root, make, _ = project

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], cwd=root,
                       check=True, capture_output=True)

    (root / ".gitignore").write_text("gpu_used\n")
    git("init", "-q")
    git("add", "-A")
    git("commit", "-qm", "x")
    runner, store, _ = make()  # creates the database under results/
    runner.run(["good"], 1, limit=1)
    assert store.get("environment")["git_uncommitted_changes"] is False
    (root / "tasks/extra.txt").write_text("changed")
    runner.run(["good"], 1, limit=2)
    # Resuming must not rewrite the conditions the earlier attempts ran under.
    assert store.get("environment")["git_uncommitted_changes"] is False
    [later] = store.get("resumed")
    assert later["git_uncommitted_changes"] is True


def test_report_says_when_a_run_was_resumed_under_different_conditions(project):
    root, make, _ = project
    runner, store, config = make()
    runner.run(["good"], 1, limit=3)
    database = root / "results/r1.sqlite"
    write_report(config, database, root)
    assert "resumed" not in (root / "docs/results.md").read_text()
    runner.run(["good"], 1, limit=3)
    write_report(config, database, root)
    text = (root / "docs/results.md").read_text()
    assert "Resumed 1 time, with the same code and hardware." in text
    store.set("resumed", [{**store.get("environment"), "driver": "999.0"}])
    write_report(config, database, root)
    assert "Resumed 1 time. These changed between sessions: driver." in (root / "docs/results.md").read_text()


def test_resume_does_only_what_is_missing(project):
    root, make, _ = project
    runner, store, config = make()
    runner.run(["good"], 1, limit=3)
    before = store.results()
    runner.run(["good"], 1, limit=4)
    after = store.results()
    assert len(after) == 4 and after[:3] == before


def test_incomplete_runs_are_not_reported(project):
    root, make, _ = project
    runner, store, config = make()
    runner.run(["good"], 1)
    runner.run(["bad"], 1, limit=2)
    store.close()
    with pytest.raises(SystemExit, match="incomplete"):
        write_report(config, root / "results/r1.sqlite", root)
    with pytest.raises(SystemExit, match="no run database"):
        write_report(config, root / "results/absent.sqlite", root)


def test_changed_tasks_cannot_join_an_old_run(project):
    root, make, _ = project
    runner, store, _ = make()
    runner.run(["good"], 1, limit=1)
    path = root / "tasks/data_lookup.yaml"
    path.write_text(path.read_text().replace("Operations department", "Sales department", 1))
    runner, store, _ = make()
    with pytest.raises(SystemExit, match="changed"):
        runner.run(["good"], 1, limit=1)


def test_a_busy_gpu_stops_the_run_before_anything_starts(project):
    _, make, gpu = project
    gpu.write_text("5000")
    runner, store, _ = make()
    with pytest.raises(SystemExit, match="Free the GPU"):
        runner.run(["good"], 1)
    assert not store.results()


def test_interval_resamples_tasks_not_attempts():
    rows = [{"task_id": t, "success": s} for t, s in (("a", 1), ("b", 0)) for _ in range(50)]
    low, high = task_interval(rows)
    assert (low, high) == (0.0, 1.0)
    assert task_interval([{"task_id": "a", "success": 1}]) == (1.0, 1.0)


def test_a_run_cut_short_for_every_model_is_still_incomplete(project):
    root, make, _ = project
    runner, store, config = make()
    runner.run(["good"], 1, limit=3)
    store.db.execute("DELETE FROM results WHERE task_id = (SELECT max(task_id) FROM results)")
    store.db.commit()
    store.close()
    with pytest.raises(SystemExit, match="incomplete"):
        write_report(config, root / "results/r1.sqlite", root)
