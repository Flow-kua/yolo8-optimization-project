from types import SimpleNamespace

import pytest

from roadopt.cases import select_pairs
from roadopt.io import save_json, sha256
from roadopt.metrics import Outcome
from roadopt.reporting import Run, mean_curve, run_statistics, summarize, test_summary as read_test_summary


def run(seed, values):
    trials = [dict(feasible=str(v is not None), status="ok", fp_per_image=v) for v in values]
    return Run("ga", seed, "feasible", {}, trials, 1.0)


def test_convergence_waits_for_all_seeds_and_keeps_previous_best():
    first = run(42, [.4, .3, .7, .1])
    second = run(43, [None, None, .5, None])
    assert list(mean_curve([first, second])) == [None, None, .4, .3]
    assert run_statistics(first, .3)["first_improvement"] == 4
    assert run_statistics(second, .3)["first_improvement"] is None


def test_no_feasible_result_and_zero_baseline_are_not_improvements():
    base = dict(recall=.5, fp_per_image=0)
    missing = summarize("ga", [], 3, base, .49, .01)
    assert missing["included"] == missing["feasible"] == 0
    assert missing["fp_per_image"] is None
    one = summarize("ga", [base], 3, base, .49, .01)
    assert one["fp_reduction_pct"] is None and one["fp_per_image_std"] is None


def test_locked_test_includes_failures_and_compares_its_own_baseline(tmp_path):
    cfg = dict(weights_sha256="model", recall_slack=.01)
    baseline = dict(provenance=dict(data_sha256="opt"), recall_min=.39)
    ids = ["B0", "ga/42", "ga/43"]
    params = [dict(id=key, confidence=.2+i*.1, nms_iou=.7) for i, key in enumerate(ids)]
    lock = tmp_path / "locked_params.json"
    save_json(lock, dict(runs=params, optimization_sha256="opt", weights_sha256="model", recall_min=.39))
    records = [dict(id=r["id"], evaluation=dict(**r, recall=recall, fp_per_image=fp))
               for r, recall, fp in zip(params, [.5, .41, .38], [.4, .1, .3])]
    save_json(tmp_path / "test.json", dict(locked_params_sha256=sha256(lock), recall_min=.39,
                                           provenance=dict(split="test"), evaluations=records))
    _, ga = read_test_summary(tmp_path, baseline, cfg)
    assert ga["feasible"] == 1 and ga["within_baseline_slack"] == 0
    assert ga["included"] == 2 and ga["fp_reduction_pct"] == pytest.approx(50)
    assert ga["recall_drop_pp"] == pytest.approx(10.5)
    save_json(lock, dict(runs=[]))
    with pytest.raises(ValueError, match="参数锁"):
        read_test_summary(tmp_path, baseline, cfg)


def test_fewer_false_positives_cannot_hide_a_newly_missed_person():
    sample = SimpleNamespace(image_id="000001", ground_truth=[1, 2])
    tp, fp = [SimpleNamespace(outcome=x) for x in [Outcome.TP, Outcome.FP]]
    before = [(sample, [tp, fp], (0,))]
    after = [(sample, [tp], (1,))]
    assert "improvement" not in select_pairs(before, after)
