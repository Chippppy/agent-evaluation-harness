"""Rebuilds every table and chart from a run database."""

from __future__ import annotations

import random
import textwrap
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import router  # noqa: E402
from .config import Config  # noqa: E402
from .store import Store  # noqa: E402

INK, MUTED, GRID, BAR = "#3b2a20", "#715b4c", "#dcc7ad", "#935625"
# Cappuccino look: milk foam, caramel and espresso.
plt.rcParams.update({"figure.facecolor": "#fbf6ee", "axes.facecolor": "#fbf6ee",
                     "savefig.facecolor": "#fbf6ee", "text.color": "#3b2a20", "font.family": "DejaVu Serif"})
START, END = "<!-- results:start -->", "<!-- results:end -->"
CATEGORIES = ["data_lookup", "multi_step", "error_recovery"]
RESAMPLES = 4000


def table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def task_interval(rows: list[dict], seed: int = 1) -> tuple[float, float]:
    """95% bootstrap interval for the success rate, resampling whole tasks.

    Repeats of one task are strongly related, so treating each attempt as independent
    would make the interval too narrow.
    """
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task_id"]].append(row["success"])
    scores = [mean(v) for _, v in sorted(by_task.items())]
    rng = random.Random(seed)
    means = [mean(rng.choices(scores, k=len(scores))) for _ in range(RESAMPLES)]
    return quantile(means, 0.025), quantile(means, 0.975)


def percent(value: float) -> str:
    return f"{value:.0%}"


def model_summary(rows: list[dict]) -> dict:
    calls = sum(r["calls"] for r in rows)
    seconds = [r["seconds"] for r in rows]
    return {
        "attempts": len(rows),
        "success": mean(r["success"] for r in rows),
        "interval": task_interval(rows),
        "grounded": mean(r["grounded_success"] for r in rows),
        "validity": sum(r["valid_calls"] for r in rows) / calls if calls else None,
        "no_answer": sum(not router.answered(r) for r in rows),
        "p50": median(seconds),
        "p95": quantile(seconds, 0.95),
        "tokens_per_s": sum(r["completion_tokens"] for r in rows) / sum(seconds),
        "energy_wh": mean(r["energy_wh"] or 0 for r in rows),
    }


def router_table(config: Config, results: list[dict], labels: dict[str, str]) -> str:
    training = [r for r in results if r["split"] == "train"]
    test = [r for r in results if r["split"] == "test"]
    typical = {m: median(r["seconds"] for r in training if r["model"] == m) for m in labels}
    budget = median(typical.values())
    policies = [(f"Always {labels[m]}", router.fixed_policy(m)) for m in labels]
    rules = {c: m for c, m in config.router.rules.items()}
    if set(rules.values()) <= set(labels):
        fallback = [m for m in config.router.fallback if m in labels]
        policies.append(("Rules router", router.rules_policy(rules, fallback)))
    policies.append(("Learned router", router.learned_policy(training)))
    policies.append((f"Learned router, {budget:.1f}s budget", router.learned_policy(training, budget)))
    rows = []
    for name, policy in policies + [("Best possible (hindsight)", None)]:
        outcome = router.evaluate(policy, test) if policy else router.oracle(test)
        rows.append([name, f"{outcome['successes']}/{outcome['tasks']}", percent(outcome["success"]),
                     f"{outcome['seconds']:.1f}", f"{outcome['energy_wh']:.3f}", outcome["fallbacks"]])
    comparison = table(["Policy", "Correct", "Success", "Mean seconds", "Mean Wh", "Fallbacks"], rows)

    chosen = router.learned_policy(training)
    picks = table(["Category", "Learned choice", "Rules choice"],
                  [[c, labels[chosen(c)[0]], labels.get(config.router.rules[c], "-")]
                   for c in CATEGORIES if any(r["category"] == c for r in training)])
    return f"{comparison}\n\nFirst choice per category:\n\n{picks}"


def chart(summaries: dict[str, dict], labels: dict[str, str], path: Path, narrow: bool = False) -> None:
    """narrow stacks the two panels, so the text stays readable on a phone."""
    models = sorted(summaries, key=lambda m: -summaries[m]["success"])
    if narrow:
        figure, (left, right) = plt.subplots(2, 1, figsize=(4.4, 0.95 * len(models) + 2.6), dpi=200)
    else:
        figure, (left, right) = plt.subplots(1, 2, figsize=(10, 0.55 * len(models) + 1.9), dpi=160, sharey=True)
    for axes, title in ((left, "Tasks answered correctly (%)"), (right, "Median seconds per task")):
        axes.set_title(title, loc="left", color=INK, fontsize=12 if narrow else 14)
        axes.tick_params(colors=MUTED, labelsize=11 if narrow else 12, length=0)
        axes.spines[["top", "right", "left"]].set_visible(False)
        axes.spines["bottom"].set_color(GRID)
        axes.grid(axis="x", color=GRID, linewidth=0.8)
        axes.set_axisbelow(True)
    for y, model in enumerate(models):
        s = summaries[model]
        value, (low, high) = s["success"] * 100, s["interval"]
        left.barh(y, value, 0.55, color=BAR)
        left.errorbar(value, y, xerr=[[max(0, value - low * 100)], [max(0, high * 100 - value)]], color=INK,
                      capsize=3, linewidth=1)
        left.annotate(f"{value:.0f}", (2, y), va="center", color="white", fontsize=11)
        right.barh(y, s["p50"], 0.55, color=BAR)
        right.annotate(f"{s['p50']:.1f}", (s["p50"], y), xytext=(4, 0), textcoords="offset points", va="center",
                       color=INK, fontsize=11)
    left.set_xlim(0, 105)
    right.margins(x=0.15)
    names = [textwrap.fill(labels[m], 13) if narrow else labels[m] for m in models]
    for axes in (left, right) if narrow else (left,):
        axes.set_yticks(range(len(models)), names)
        axes.invert_yaxis()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def resume_note(first: dict, later: list[dict]) -> str:
    """Whether the attempts of a resumed run can be treated as one set of measurements."""
    changed = sorted({key for session in later for key, value in session.items()
                      if key != "started" and value != first.get(key)})
    times = f"Resumed {len(later)} time{'s' if len(later) > 1 else ''}"
    if changed:
        return f"{times}. These changed between sessions: {', '.join(changed)}."
    return f"{times}, with the same code and hardware."


def write_report(config: Config, database: Path, root: Path) -> None:
    if not database.exists():
        raise SystemExit(f"no run database at {database}")
    store = Store(database)
    results, models, environment = store.results(), store.models(), store.get("environment")
    settings, planned = store.get("settings"), store.get("planned")
    resumed = store.get("resumed", [])
    store.close()
    if not results:
        raise SystemExit("the run has no results")
    labels = {m["model"]: m["label"] for m in models if any(r["model"] == m["model"] for r in results)}
    tasks, repeats = set(planned["tasks"]), planned["repeats"]
    expected = {(t, r) for t in tasks for r in range(1, repeats + 1)}
    # Transport errors are not answers; resuming the run retries them.
    incomplete = [labels[m] for m in labels
                  if {(r["task_id"], r["repeat"]) for r in results
                      if r["model"] == m and r["status"] != "error"} != expected]
    if incomplete:
        raise SystemExit(f"the run is incomplete for: {', '.join(incomplete)}. Resume it before reporting.")
    absent = [config.models[m].label if m in config.models else m for m in planned["models"] if m not in labels]

    summaries = {m: model_summary([r for r in results if r["model"] == m]) for m in labels}
    overview = table(
        ["Model", "Correct", "95% interval", "Correct using the required tools", "Valid tool calls",
         "No usable answer", "Seconds p50 / p95", "Output tokens/s", "Wh per task", "Load s"],
        [[labels[m], percent(s["success"]), f"{percent(s['interval'][0])}–{percent(s['interval'][1])}",
          percent(s["grounded"]), "-" if s["validity"] is None else f"{s['validity']:.1%}",
          f"{s['no_answer']}/{s['attempts']}", f"{s['p50']:.1f} / {s['p95']:.1f}", f"{s['tokens_per_s']:.0f}",
          f"{s['energy_wh']:.3f}", next(x["load_s"] for x in models if x["model"] == m)]
         for m, s in summaries.items()])
    categories = table(["Model", *CATEGORIES], [
        [labels[m], *(f"{sum(r['success'] for r in rows)}/{len(rows)}" if rows else "-"
                      for c in CATEGORIES
                      for rows in [[r for r in results if r["model"] == m and r["category"] == c]])]
        for m in labels])
    wrong = defaultdict(int)
    for row in results:
        wrong[row["task_id"]] += not row["success"]
    total = len(labels) * repeats
    hardest = table(["Task", "Failed attempts"],
                    [[t, f"{n}/{total}"] for t, n in sorted(wrong.items(), key=lambda x: (-x[1], x[0]))[:6] if n])

    plots = root / "results/plots"
    plots.mkdir(parents=True, exist_ok=True)
    chart(summaries, labels, plots / "models.png")
    chart(summaries, labels, plots / "models-phone.png", narrow=True)
    run_id = database.stem
    intro = (f"Run `{run_id}`: {len(tasks)} tasks × {repeats} repeats × {len(labels)} models on "
             f"{environment['gpu']}, temperature {settings['temperature']}. Raw attempts with full traces: "
             f"`results/{run_id}.sqlite`.")
    if absent:
        intro += f" Configured but not measured: {', '.join(absent)}."
    if resumed:
        intro += " " + resume_note(environment, resumed)

    def body(prefix: str) -> str:
        return "\n\n".join([
            intro,
            "### Models", overview,
            f"![Success and latency by model]({prefix}results/plots/models.png)",
            "### Success by category", categories,
            "### Router, scored on the test tasks only", router_table(config, results, labels),
            "### Tasks that failed most", hardest or "None.",
        ])

    (root / "docs/results.md").write_text(
        "# Results\n\nGenerated by `agent-eval report`. Do not edit by hand.\n\n" + body("../") + "\n")
    readme = (root / "README.md").read_text()
    if START in readme and END in readme:
        head, rest = readme.split(START, 1)
        (root / "README.md").write_text(f"{head}{START}\n{body('')}\n{END}{rest.split(END, 1)[1]}")
