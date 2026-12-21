"""复核正式实验，输出同候选集去约束对照和最终统计，不启动模型。"""
from collections import defaultdict
from statistics import mean

from main_2000 import cfg, jobs, results, lock
from roadopt.io import load_json, save_json, project_path
from roadopt.reporting import read_runs, test_summary, group_summary, write_table, run_statistics


def audit():
    sets = [{r["id"] for r in load_json(project_path(cfg, "splits_dir") / (s+".json"))["images"]}
            for s in ("dev", "optimization", "test")]
    assert list(map(len, sets)) == [200, 1400, 400] and len(set.union(*sets)) == 2000
    base = load_json(results / "baseline.json")
    runs, notes = read_runs(results, cfg, base)
    assert not notes and len(runs) == len(jobs) and {(r.method, r.seed) for r in runs} == set(jobs)
    b0 = base["evaluation"]
    groups, control, init = defaultdict(list), [], {}
    for run in runs:
        assert len(run.trials) == cfg["search"]["budget"]
        if run.method != "random":
            points = [(r["confidence"], r["nms_iou"], r["tp"], r["fp"]) for r in run.trials[:6]]
            assert init.setdefault(run.seed, points) == points
        for r in run.trials:
            assert int(r["images"]) == 1400 and int(r["tp"]) + int(r["fn"]) == b0["ground_truth"]
            assert (r["feasible"] == "True") == (float(r["recall"]) >= base["recall_min"])
        free = min(run.trials, key=lambda r: (int(r["fp"]), -int(r["tp"]), float(r["confidence"]), float(r["nms_iou"])))
        control.append(dict(run=run.key, unconstrained_fp=int(free["fp"]), unconstrained_recall=float(free["recall"]),
                            meets_floor=free["feasible"] == "True", constrained_fp=run.best["fp"] if run.best else None,
                            constrained_recall=run.best["recall"] if run.best else None))
        group = groups[run.method]
        if run.best:
            group.append(run.best)
    out = results / "audit"
    out.mkdir(exist_ok=True)
    write_table(out/"control.csv", control)
    write_table(out/"efficiency.csv", [run_statistics(r, b0["fp_per_image"]) for r in runs])
    record = dict(optimization=group_summary(groups, b0, base["recall_min"], cfg),
                  evaluations=sum(len(r.trials) for r in runs), floor=base["recall_min"], baseline=b0,
                  control_fail=sum(not x["meets_floor"] for x in control),
                  free_mean_fp=mean(x["unconstrained_fp"] for x in control),
                  free_mean_recall=mean(x["unconstrained_recall"] for x in control),
                  seconds=sum(r.seconds for r in runs))
    if (results/"test.json").exists():
        record["test"] = test_summary(results, base, cfg)
        data = load_json(results/"test.json")["evaluations"]
        assert all(r["evaluation"]["images"] == 400 for r in data)
        assert {r["id"] for r in data} == {"B0", *(r.key for r in runs if r.best)}
        record["test_base"] = next(r["evaluation"] for r in data if r["id"] == "B0")
        record["params"] = load_json(lock)["runs"]
        record["test_values"] = {r["id"]: r["evaluation"] for r in data}
    save_json(out/"verified.json", record)
    print(record["evaluations"], "次评价，去约束后低于下限的运行数", record["control_fail"])
    for r in record.get("test", record["optimization"]):
        print(r["method"], r["included"], r["feasible"], r["within_baseline_slack"], r["fp_per_100"], r["recall"])


if __name__ == "__main__":
    audit()
