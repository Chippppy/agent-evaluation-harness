"""The published numbers must follow from the committed run database."""

import csv
import json
import re
import shutil
import sqlite3
from pathlib import Path
from statistics import mean

from agent_eval import router
from agent_eval.agent import Call, Trace
from agent_eval.config import load_config
from agent_eval.report import write_report
from agent_eval.scoring import score
from agent_eval.tasks import load_tasks

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "results/main.sqlite"
README = " ".join((ROOT / "README.md").read_text().split())


def read(query):
    with sqlite3.connect(f"file:{DATABASE}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute(query)]


ROWS = read("SELECT * FROM results")
TEST = [r for r in ROWS if r["split"] == "test"]
TRAIN = [r for r in ROWS if r["split"] == "train"]


def says(text):
    assert " ".join(text.split()) in README, text


def of(model, rows=ROWS):
    return [r for r in rows if r["model"] == model]


def correct(rows):
    return sum(r["success"] for r in rows)


def test_run_is_complete_and_clean():
    assert len(ROWS) == 360 and not any(r["status"] == "error" for r in ROWS)
    [environment] = read("SELECT value FROM run WHERE key = 'environment'")
    assert json.loads(environment["value"])["git_uncommitted_changes"] is False
    assert b"/home/" not in DATABASE.read_bytes()
    says("360 attempts")


def test_every_score_can_be_recalculated_from_the_stored_trace():
    tasks = {t.id: t for t in load_tasks(ROOT / "tasks")}
    for row in ROWS:
        data = json.loads(row["trace"])
        data["calls"] = [Call(**c) for c in data["calls"]]
        again = score(tasks[row["task_id"]], Trace(**data))
        for field in ("success", "grounded_success", "formatted", "calls", "valid_calls", "answer"):
            assert again[field] == row[field], (row["model"], row["task_id"], row["repeat"], field)


def test_router_claims():
    models = {r["model"] for r in ROWS}
    learned = router.evaluate(router.learned_policy(TRAIN), TEST)
    single = {m: router.evaluate(router.fixed_policy(m), TEST) for m in models}
    q4, q6 = single["qwen-q4"], single["qwen-q6"]
    assert learned["successes"] == q4["successes"] == q6["successes"] == learned["tasks"] == 45
    says("answered 45 of 45, as did either Qwen model used alone")
    # The model one would choose from the training tasks alone, and it is the only perfect one there.
    assert [m for m in models if correct(of(m, TRAIN)) == len(of(m, TRAIN))] == ["qwen-q6"]
    says(f"{learned['seconds']:.1f} s against {q6['seconds']:.1f} s on average")
    says(f"{learned['energy_wh']:.3f} Wh of GPU energy against {q6['energy_wh']:.3f} Wh per task")
    says(f"quicker still at {q4['seconds']:.1f} s and {q4['energy_wh']:.3f} Wh")
    assert max(single.values(), key=lambda o: (o["successes"], -o["seconds"])) == q4


def test_quantisation_claims():
    says(f"answered {correct(of('qwen-q4'))} of 90 correctly against {correct(of('qwen-q6'))} of 90")
    energy = {m: mean(r["energy_wh"] for r in of(m)) for m in ("qwen-q4", "qwen-q6")}
    says(f"using {energy['qwen-q4']:.3f} Wh per task against {energy['qwen-q6']:.3f} Wh")
    [miss] = [r for r in of("qwen-q4") if not r["success"]]
    assert miss["status"] == "answered" and not miss["formatted"]
    assert "undefined" in json.loads(miss["trace"])["answer_text"]


def test_failure_claims():
    failures = [r for r in ROWS if not r["success"]]
    loops = [r for r in failures if r["status"] == "step_limit"]
    assert (len(failures), len(loops)) == (14, 13)
    assert (len(of("muse", loops)), len(of("inkling", loops))) == (9, 4)
    assert sum(r["calls"] for r in ROWS) == sum(r["valid_calls"] for r in ROWS)
    says("13 of the 14 failures")
    broken = [r for r in loops if r["category"] == "error_recovery"]
    assert len(broken) > len(loops) / 2  # "mostly on tasks where something was broken or missing"
    recovery = {m: correct([r for r in of(m) if r["category"] == "error_recovery"])
                for m in ("muse", "qwen-q6", "qwen-q4", "inkling")}
    says(f"Muse Glimmer answered {recovery.pop('muse')} of 30")
    says(f"the others {min(recovery.values())} to {max(recovery.values())}")


def test_the_earlier_run_had_the_same_outcomes():
    columns = "model task_id repeat status success calls answer".split()
    with (ROOT / "results/earlier-run-outcomes.csv").open(newline="") as handle:
        earlier = [[row[c] for c in columns] for row in csv.DictReader(handle)]
    now = [["" if row[c] is None else str(row[c]) for c in columns] for row in ROWS]
    assert sorted(earlier) == sorted(now) and len(now) == 360
    says("gave the same outcome, answer and number of calls on all 360 attempts")


def test_report_regenerates_exactly(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "results").mkdir()
    shutil.copy(DATABASE, tmp_path / "results/main.sqlite")
    shutil.copy(ROOT / "README.md", tmp_path / "README.md")
    write_report(load_config(ROOT / "config/matrix.toml"), tmp_path / "results/main.sqlite", tmp_path)
    for name in ("README.md", "docs/results.md"):
        assert (tmp_path / name).read_text() == (ROOT / name).read_text(), name


def test_every_figure_in_the_write_up_appears_in_the_published_results():
    post = (ROOT / "docs/blog/AgentEvaluation-Post.html").read_text()
    body = post.split('<div class="post-body container">')[1].split("</article>")[0]
    text = re.sub(r"<[^>]+>", " ", body)
    published = (ROOT / "README.md").read_text() + (ROOT / "docs/results.md").read_text()
    method = {"5090"}
    figures = set(re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)) - method
    missing = sorted(f for f in figures if f not in published)
    assert not missing, missing


def test_write_up_images_are_the_current_charts():
    for asset, plot in [
        ("agent-eval-models", "models"),
        ("agent-eval-models-phone", "models-phone"),
    ]:
        assert (ROOT / f"docs/assets/{asset}.png").read_bytes() == (ROOT / f"results/plots/{plot}.png").read_bytes()
    post = (ROOT / "docs/blog" / next((ROOT / "docs/blog").glob("*-Post.html")).name).read_text()
    # favicon.png belongs to the website; every picture the post shows must be in this repository.
    for name in re.findall(r'(?:src|srcset)="\.\./assets/([^"]+)"', post):
        assert (ROOT / "docs/assets" / name).is_file(), name
