from dataclasses import replace

import pytest

from roadopt.algorithms import bayesian, ga, grid, pso, random_search, sa
from roadopt.dataset import make_splits
from roadopt.metrics import Counts, summarize
from roadopt.objective import evaluate_objective, rank_key
from roadopt.runner import run_search


CONFIG = {"budget": 36, "confidence": [0.05, 0.6], "nms_iou": [0.3, 0.8], "grid_shape": [6, 6]}


def evaluate(c, t):
    return evaluate_objective(c, t, summarize(Counts(6, 2, 4, 0, 10)), 0.6)


def test_disjoint_stratified_reproducible_splits():
    counts = {f"{i:06d}": i % 3 for i in range(80)}
    sizes = dict(dev=6, optimization=12, test=9)
    first = make_splits(counts, sizes, 2026)
    assert first == make_splits(dict(reversed(list(counts.items()))), sizes, 2026)
    assert first != make_splits(counts, sizes, 2027)
    assert {name: len(ids) for name, ids in first.items()} == sizes
    assert len({key for ids in first.values() for key in ids}) == sum(sizes.values())
    assert all(set(map(counts.get, ids)) == {0, 1, 2} for ids in first.values())


def test_rank_orders_feasibility_and_score_ties():
    feasible = evaluate(0.2, 0.5)
    low_fp = evaluate_objective(0.4, 0.7, summarize(Counts(5, 0, 5, 0, 10)), 0.6)
    assert rank_key(feasible) < rank_key(low_fp)
    assert feasible.score < 1 < low_fp.score
    assert rank_key(replace(feasible, recall=0.7)) < rank_key(feasible)
    assert rank_key(replace(feasible, confidence=0.1)) < rank_key(feasible)


def test_grid_budget_and_boundaries():
    result = run_search("grid", grid.run_search, evaluate, CONFIG, 42)
    assert result.error is None
    assert len(result.trials) == 36
    assert len({(row["confidence"], row["nms_iou"]) for row in result.trials}) == 36
    assert result.best.confidence == 0.05
    assert result.best.nms_iou == 0.30


def test_pairing_and_seed_determinism():
    a = run_search("random", random_search.run_search, evaluate, CONFIG, 43)
    b = run_search("ablation", random_search.run_search, evaluate, {**CONFIG, "fixed_nms_iou": 0.7}, 43)
    c = run_search("random", random_search.run_search, evaluate, CONFIG, 43)
    assert [row["confidence"] for row in a.trials] == [row["confidence"] for row in b.trials]
    assert [row["nms_iou"] for row in a.trials] == [row["nms_iou"] for row in c.trials]
    assert {row["nms_iou"] for row in b.trials} == {0.7}


def test_repeats_count_and_over_budget_is_error():
    def repeats(fn, config, seed):
        fn(0.1, 0.5)
        fn(0.1, 0.5)

    result = run_search("repeat", repeats, evaluate, {**CONFIG, "budget": 2}, 42)
    assert [row["cache_hit"] for row in result.trials] == [False, True]
    error = run_search("repeat", repeats, evaluate, {**CONFIG, "budget": 1}, 42)
    assert len(error.trials) == 1
    assert error.best is None
    assert "budget exhausted" in error.error


def test_failed_bounds_are_logged():
    def invalid(fn, config, seed):
        fn(0.02, 0.8)

    result = run_search("invalid", invalid, evaluate, CONFIG, 42)
    assert result.trials[0]["status"] == "failed"
    assert "outside" in result.trials[0]["error"]


def test_infeasible_run_never_returns_best():
    result = run_search("grid", grid.run_search, lambda c, t: replace(evaluate(c, t), feasible=False),
                        CONFIG, 42)
    assert result.error is None
    assert result.best is None


@pytest.mark.parametrize("module", [pso, sa])
def test_member_templates_are_deliberately_unimplemented(module):
    with pytest.raises(NotImplementedError):
        module.run_search(None, CONFIG, 42)


@pytest.mark.parametrize("module", [ga, bayesian])
def test_optimizer_budget_and_rank(module):
    config = dict(CONFIG, recall_min=0.6)
    result = run_search(module.__name__, module.run_search, evaluate, config, 42)
    assert result.error is None
    assert len(result.trials) == config["budget"]
    assert result.best.feasible
    assert result.best.confidence == min(t["confidence"] for t in result.trials)
