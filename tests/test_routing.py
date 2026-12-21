import pytest
from triage.inference.routing import evaluate_replay, route


def test_no_escalation_on_rollback_or_high_confidence():
    for mode in ["baseline", "cascade"]:
        assert route("high", 0.8, lambda: pytest.fail("unneeded"), mode=mode) == ("high", None)
    assert route("high", 0.1, lambda: pytest.fail("rollback"), mode="baseline") == ("high", None)


def test_shadow_never_replaces_baseline():
    assert route("high", 0.1, lambda: "low") == ("high", "low")
    assert route("high", 0.1, lambda: "low", mode="cascade") == ("low", "low")
    with pytest.raises(ValueError):
        route("high", float("nan"), lambda: "low")


def test_replay_quality_by_window():
    result = evaluate_replay(["a", "b"] * 4, ["a"] * 8, [0.9, 0.4] * 4, ["a", "b"] * 4, ["a", "b"])
    assert result["cascade_f1"] == 1
    assert result["escalations"] == 4
    assert result["baseline_f1"] < 1
    assert all(w["disagreement"] == 0.5 for w in result["windows"])
