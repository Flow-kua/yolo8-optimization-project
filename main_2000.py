"""KITTI 2000 张实验。默认只检查配置，最终测试单独运行。"""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from roadopt import cli
from importlib import import_module
from roadopt.dataset import verify_data
from roadopt.io import load_config, load_json, save_json, project_path
from roadopt.reporting import read_runs

cfg = load_config(ROOT / "configs/experiment_2000.yaml")
results = project_path(cfg, "results_dir")
lock = results / "locked_params.json"
jobs = [(method, seed) for method in cfg["methods"] for seed in cfg["search"]["seeds"]]


def check():
    default = load_config(ROOT / "configs/experiment.yaml")
    for key in ("data_dir", "splits_dir", "cache_dir", "results_dir"):
        if project_path(cfg, key).resolve() == project_path(default, key).resolve():
            raise ValueError(f"目录与默认实验重复：{key}")
    if cfg["split_sizes"] != dict(dev=200, optimization=1400, test=400):
        raise ValueError("请检查数据划分")
    for method in cfg["methods"]:
        module = import_module("roadopt.algorithms." + ("random_search" if method == "random" else method))
        if getattr(module, "TEMPLATE", False) or not callable(getattr(module, "run_search", None)):
            raise RuntimeError(f"未实现 {method}")
    print(cfg["split_sizes"], len(jobs), "次搜索", results)


def prepare(splits):
    labels = ROOT / "data/kitti-labels.zip"
    cli.prepare_data(cfg, splits, label_zip=labels if labels.is_file() else None)
    info = verify_data(cfg, splits)
    for split, details in info.items():
        path = results / f"{split}_data.json"
        if path.exists() and load_json(path) != details:
            raise ValueError(f"{split} 数据发生变化")
        save_json(path, details)
        print(split, details)
        if not cli.create_cache(cfg, split)["validated"]:
            raise RuntimeError(f"{split} 缓存与官方预测不一致")


def completed(method, seed):
    folder = results / method / str(seed)
    runtime = load_json(folder / "runtime.json")
    saved = load_config(folder / "config.yaml")
    b0 = load_json(results / "baseline.json")
    expected = dict(cfg["search"])
    if method == "bayesian":
        expected["recall_min"] = b0["recall_min"]
    if (runtime["status"] not in ("feasible", "no_feasible_candidate")
            or runtime["calls"] != expected["budget"] or saved["search"] != expected
            or saved["recall_min"] != b0["recall_min"]
            or not cli.same_experiment(saved, b0["provenance"])):
        raise ValueError(f"请检查已有记录：{folder}")
    return runtime["status"] == "feasible"


def search():
    b0 = load_json(results / "baseline.json")
    ev = cli.Evaluator(cfg, "optimization")
    if ev.frames is None or not cli.same_experiment(b0["provenance"], cli.receipt(cfg, ev, "optimization")):
        raise RuntimeError("请检查优化集缓存与基线")
    for method, seed in jobs:
        folder = results / method / str(seed)
        if (folder / "runtime.json").exists():
            completed(method, seed)
            print("已完成", method, seed)
            continue
        args = SimpleNamespace(algorithm=method, seed=seed, budget=None, grid_shape=None, official=False)
        print(cli.run_candidate_search(cfg, args), flush=True)
        completed(method, seed)
    cli.build_report(results, cfg)


def final():
    if (results / "test.json").exists():
        raise RuntimeError("已经完成独立测试")
    records, notes = read_runs(results, cfg, load_json(results / "baseline.json"))
    if notes or {(r.method, r.seed) for r in records} != set(jobs):
        raise RuntimeError(f"搜索记录未通过核对，不能锁定：{notes}")
    runs = [results / m / str(s) for m, s in jobs if completed(m, s)]
    if not runs:
        raise ValueError("没有可行结果")
    if not lock.exists():
        cli.freeze(cfg, runs)
    expected = [{"id": "B0", **cfg["baseline"]}]
    expected.extend({"id": f"{r.method}/{r.seed}", **{k: r.best[k] for k in cfg["baseline"]}}
                    for r in records if r.best)
    if sorted(load_json(lock)["runs"], key=lambda r: r["id"]) != sorted(expected, key=lambda r: r["id"]):
        raise ValueError("锁定参数和优化集记录不一致")
    prepare(["test"])
    cli.final_test(cfg, lock)
    cli.build_report(results, cfg)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("step", nargs="?", default="check",
                        choices=("check", "prepare", "search", "report", "final"))
    step = parser.parse_args().step
    check()
    if step in ("prepare", "search") and lock.exists():
        parser.error("参数已经锁定")
    if step == "prepare":
        if list(results.glob("*/*/runtime.json")):
            parser.error("已有搜索记录，请直接运行 search")
        cli.check(cfg)
        prepare(["dev", "optimization"])
        cli.baseline(cfg, "dev")
        print(cli.baseline(cfg, "optimization"))
    elif step == "search":
        search()
    elif step == "report":
        cli.build_report(results, cfg)
    elif step == "final":
        final()
