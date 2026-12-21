"""从已保存的搜索记录汇总展示数据。测试集只读，单独比较其自身的基线。"""
import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

from roadopt.io import load_config, load_json, sha256

NAMES = {"B0": "默认参数", "grid": "网格搜索", "random": "随机搜索", "ga": "遗传算法",
         "bayesian": "贝叶斯优化", "pso": "粒子群", "sa": "模拟退火", "ablation": "固定 NMS"}


@dataclass
class Run:
    method: str
    seed: int
    status: str
    best: dict | None
    trials: list
    seconds: float

    @property
    def key(self):
        return f"{self.method}/{self.seed}"

    def curve(self):
        best = None
        for row in self.trials:
            if row["status"] == "ok" and row["feasible"] == "True":
                fp = float(row["fp_per_image"])
                best = fp if best is None else min(best, fp)
            yield best


def read_runs(root, cfg, baseline):
    """过滤协议、数据、搜索预算不一致的记录，明确列出缺失及异常种子。"""
    runs, notes = [], []
    expected = cfg["search"]
    base = baseline["evaluation"]
    signature = baseline["provenance"]
    if (signature["split"] != "optimization" or base["images"] != cfg["split_sizes"]["optimization"]
            or any(cfg[k] != signature[k] for k in ("weights_sha256", "matching_iou", "ignore_coverage",
                                                       "imgsz", "rect", "batch", "max_det"))
            or any(base[k] != v for k, v in cfg["baseline"].items())
            or baseline["recall_min"] != max(0, base["recall"] - cfg["recall_slack"])):
        raise ValueError("配置与优化集基线不一致，请先核对实验目录")
    for file in sorted(Path(root).glob("*/*/trials.csv")):
        folder = file.parent
        method = folder.parent.name
        if "methods" in cfg and method not in cfg["methods"]:
            continue
        key = f"{method}/{folder.name}"
        if not folder.name.isdigit() or int(folder.name) not in expected["seeds"]:
            notes.append(f"{key} 种子不在当前协议中")
            continue
        try:
            meta = load_config(folder / "config.yaml")
            runtime = load_json(folder / "runtime.json")
            best = load_json(folder / "best_optimization_metrics.json")
            with file.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
        except (FileNotFoundError, ValueError) as exc:
            notes.append(f"{key} 记录不完整，{exc}")
            continue
        if (any(meta.get(k) != v for k, v in signature.items() if k != "revision")
                or meta["recall_min"] != baseline["recall_min"]
                or any(meta["search"].get(k) != v for k, v in expected.items())
                or (method == "ablation" and meta["search"].get("fixed_nms_iou") != base["nms_iou"])):
            notes.append(f"{key} 数据或协议不一致，已排除")
            continue
        status = runtime["status"]
        feasible = [r for r in rows if r["status"] == "ok" and r["feasible"] == "True"]
        if (status not in ("feasible", "no_feasible_candidate")
                or len(rows) != expected["budget"] or runtime["calls"] != len(rows)
                or any(r["status"] != "ok" or int(r["trial"]) != i or r["seed"] != folder.name
                       or r["algorithm"] != method for i, r in enumerate(rows, 1))
                or bool(feasible) != (status == "feasible") or bool(best) != bool(feasible)
                or (best and not matches_best(best, feasible, baseline["recall_min"]))):
            notes.append(f"{key} 运行失败或记录不完整")
            status, best, rows = "error", None, []
        runs.append(Run(method, int(folder.name), status, best, rows, runtime["seconds"]))
    for method in sorted({r.method for r in runs} - {"grid"}):
        absent = set(expected["seeds"]) - {r.seed for r in runs if r.method == method}
        if absent:
            notes.append(f"{method} 缺少种子 {sorted(absent)}")
    return runs, notes


def matches_best(best, feasible, floor):
    # 同一目录重跑中途，上一轮最优解文件可能还没更新。
    def key(row):
        return (float(row["fp_per_image"]), -float(row["recall"]),
                float(row["confidence"]), float(row["nms_iou"]))
    return best["feasible"] and best["recall"] >= floor and key(best) == min(map(key, feasible))


def reduction(base, fp):
    return 100 * (1 - fp / base) if base and fp is not None else None


def summarize(method, values, expected, base, floor, slack):
    """优化集传入各次可行最优解。测试集传入全部已锁定结果，包括未达标项。"""
    fps = [row["fp_per_image"] for row in values]
    recall = mean(row["recall"] for row in values) if values else None
    fp = mean(fps) if fps else None
    return dict(method=method, name=NAMES.get(method, method), planned=expected, included=len(values),
                feasible=sum(row["recall"] >= floor for row in values),
                within_baseline_slack=sum(row["recall"] >= base["recall"] - slack for row in values),
                fp_per_image=fp, fp_per_100=100 * fp if fps else None,
                fp_per_image_std=stdev(fps) if len(fps) > 1 else None,
                fp_reduction_pct=reduction(base["fp_per_image"], fp),
                recall=recall, recall_drop_pp=100 * (base["recall"] - recall) if values else None)


def group_summary(groups, base, floor, cfg, *, test=False):
    rows = [summarize("B0", [base], 1, base, floor, cfg["recall_slack"])]
    for method in sorted(groups, key=lambda m: list(NAMES).index(m) if m in NAMES else len(NAMES)):
        values = groups[method]
        planned = len(values) if test else (1 if method == "grid" else len(cfg["search"]["seeds"]))
        rows.append(summarize(method, values, planned, base, floor, cfg["recall_slack"]))
    return rows


def test_summary(root, baseline, cfg):
    lockfile = root / "locked_params.json"
    lock, data = load_json(lockfile), load_json(root / "test.json")
    by_id = {r["id"]: r["evaluation"] for r in data["evaluations"]}
    if (data["locked_params_sha256"] != sha256(lockfile) or data["provenance"]["split"] != "test"
            or lock["optimization_sha256"] != baseline["provenance"]["data_sha256"]
            or data["recall_min"] != lock["recall_min"] or lock["recall_min"] != baseline["recall_min"]
            or lock["weights_sha256"] != cfg["weights_sha256"]
            or len(by_id) != len(data["evaluations"]) or len(by_id) != len(lock["runs"])
            or set(by_id) != {r["id"] for r in lock["runs"]}
            or any(by_id[r["id"]][k] != r[k] for r in lock["runs"] for k in ("confidence", "nms_iou"))):
        raise ValueError("独立测试记录与参数锁不匹配")
    groups = {}
    for key, row in by_id.items():
        if key != "B0":
            groups.setdefault(key.split("/")[0], []).append(row)
    return group_summary(groups, by_id["B0"], data["recall_min"], cfg, test=True)


def write_table(file, rows):
    if rows:
        with file.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def mean_curve(runs):
    """所有种子都找到可行点后才开始取均值，避免起点随可行样本数变化。"""
    for step in zip(*(r.curve() for r in runs), strict=True):
        yield mean(step) if None not in step else None


def run_statistics(run, base):
    curve = list(run.curve())
    def first(condition):
        return next((i for i, x in enumerate(curve, 1) if x is not None and condition(x)), None)
    return dict(run=run.key, status=run.status, seconds=run.seconds, calls=len(curve),
                first_feasible=first(lambda x: True), first_improvement=first(lambda x: x < base),
                first_best=first(lambda x: x == curve[-1]),
                feasible_ratio=sum(t["feasible"] == "True" for t in run.trials) / len(curve) if curve else None,
                fp_reduction_pct=reduction(base, curve[-1]) if curve else None)
