"""Chooses a model per task, and evaluates that choice on recorded results.

The policies see only what is known before a task runs: its category and an optional
latency budget. The learned policy is fitted on the training tasks and every policy is
scored on the test tasks. Evaluation replays measured outcomes; no model is re-run.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from statistics import mean, median

Policy = Callable[[str], list[str]]  # category -> models in order of preference


@dataclass(frozen=True)
class Stats:
    success: float
    seconds: float  # median


def statistics_by_category(results: list[dict]) -> dict[str, dict[str, Stats]]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in results:
        groups[row["category"], row["model"]].append(row)
    out: dict[str, dict[str, Stats]] = defaultdict(dict)
    for (category, model), rows in groups.items():
        out[category][model] = Stats(mean(r["success"] for r in rows), median(r["seconds"] for r in rows))
    return dict(out)


def learned_policy(training: list[dict], budget_s: float | None = None) -> Policy:
    """Per category, prefer the highest success rate, then the lower latency.

    With a budget, models whose median latency exceeds it come after those within it.
    """
    stats = statistics_by_category(training)
    ranking = {
        category: sorted(models, key=lambda m: (
            budget_s is not None and models[m].seconds > budget_s,
            -models[m].success, models[m].seconds, m))
        for category, models in stats.items()
    }
    return lambda category: ranking[category]


def rules_policy(rules: dict[str, str], fallback: list[str]) -> Policy:
    def choose(category: str) -> list[str]:
        first = rules[category]
        return [first, *(m for m in fallback if m != first)]

    return choose


def fixed_policy(model: str) -> Policy:
    return lambda category: [model]


def answered(row: dict) -> bool:
    """Whether a router could tell, without knowing the right answer, that this worked."""
    return row["status"] == "answered" and bool(row["formatted"])


def evaluate(policy: Policy, test: list[dict]) -> dict:
    """Replay a policy over every (task, repeat), falling back when a model gives no answer."""
    attempts: dict[tuple[str, int], dict[str, dict]] = defaultdict(dict)
    for row in test:
        attempts[row["task_id"], row["repeat"]][row["model"]] = row
    outcomes, chosen = [], defaultdict(int)
    for by_model in attempts.values():
        category = next(iter(by_model.values()))["category"]
        order = [m for m in policy(category) if m in by_model]
        if not order:
            raise ValueError(f"no recorded result for the policy's choice in {category}")
        tried = []
        for model in order:
            tried.append(by_model[model])
            if answered(by_model[model]):
                break
        chosen[order[0]] += 1
        outcomes.append({
            "success": tried[-1]["success"],
            "seconds": sum(r["seconds"] for r in tried),
            "energy_wh": sum(r["energy_wh"] or 0 for r in tried),
            "fallbacks": len(tried) - 1,
        })
    return {
        "tasks": len(outcomes),
        "successes": sum(o["success"] for o in outcomes),
        "success": mean(o["success"] for o in outcomes),
        "seconds": mean(o["seconds"] for o in outcomes),
        "energy_wh": mean(o["energy_wh"] for o in outcomes),
        "fallbacks": sum(o["fallbacks"] for o in outcomes),
        "chosen": dict(chosen),
    }


def oracle(test: list[dict]) -> dict:
    """The upper bound: for each attempt, the fastest model that got it right, if any."""
    attempts: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in test:
        attempts[row["task_id"], row["repeat"]].append(row)
    best = [min(rows, key=lambda r: (-r["success"], r["seconds"])) for rows in attempts.values()]
    return {
        "tasks": len(best), "successes": sum(r["success"] for r in best),
        "success": mean(r["success"] for r in best), "seconds": mean(r["seconds"] for r in best),
        "energy_wh": mean(r["energy_wh"] or 0 for r in best), "fallbacks": 0, "chosen": {},
    }
