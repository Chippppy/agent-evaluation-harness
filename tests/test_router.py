import pytest

from agent_eval import router


def row(model, task, success, seconds=1.0, category="data_lookup", repeat=1, status="answered", formatted=1):
    return {"model": model, "task_id": task, "repeat": repeat, "category": category, "success": success,
            "seconds": seconds, "energy_wh": seconds / 10, "status": status, "formatted": formatted}


TRAIN = [
    row("small", "a", 1, 1), row("small", "b", 1, 1), row("big", "a", 1, 5), row("big", "b", 1, 5),
    row("small", "c", 0, 1, "multi_step"), row("big", "c", 1, 5, "multi_step"),
]


def test_learned_policy_prefers_success_then_speed():
    policy = router.learned_policy(TRAIN)
    assert policy("data_lookup") == ["small", "big"]
    assert policy("multi_step") == ["big", "small"]


def test_latency_budget_outranks_success():
    assert router.learned_policy(TRAIN, budget_s=2)("multi_step")[0] == "small"


def test_rules_policy_orders_fallbacks():
    policy = router.rules_policy({"multi_step": "big"}, ["small", "big", "other"])
    assert policy("multi_step") == ["big", "small", "other"]


def test_fallback_only_when_no_usable_answer_and_costs_are_added():
    test = [
        row("big", "x", 0, 4, status="timeout", formatted=0), row("small", "x", 1, 1),
        row("big", "y", 0, 3), row("small", "y", 1, 1),  # a confident wrong answer is accepted
    ]
    result = router.evaluate(lambda c: ["big", "small"], test)
    assert (result["successes"], result["fallbacks"]) == (1, 1)
    assert result["seconds"] == pytest.approx((5 + 3) / 2)
    assert result["energy_wh"] == pytest.approx((0.5 + 0.3) / 2)


def test_repeats_are_separate_attempts():
    test = [row("m", "x", 1, repeat=1), row("m", "x", 0, repeat=2)]
    assert router.evaluate(router.fixed_policy("m"), test)["tasks"] == 2


def test_oracle_is_the_upper_bound():
    test = [row("a", "x", 1, 3), row("b", "x", 1, 2), row("c", "x", 0, 1)]
    result = router.oracle(test)
    assert (result["success"], result["seconds"]) == (1, 2)


def test_a_policy_naming_an_unrun_model_is_an_error():
    with pytest.raises(ValueError):
        router.evaluate(router.fixed_policy("absent"), TRAIN)
