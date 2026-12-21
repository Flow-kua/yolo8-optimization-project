"""可复现实验命令。"""
from argparse import ArgumentParser
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
import json
import platform
import subprocess
from time import perf_counter

import yaml

from roadopt.cache import save_cache
from roadopt.dataset import SPLITS, load_split, verify_data
from roadopt.download import prepare_data
from roadopt.evaluator import Evaluator, verify_cache
from roadopt.inference import capture, metadata, setup
from roadopt.io import load_config, load_json, project_path, save_json, sha256
from roadopt.objective import evaluate_objective
from roadopt.plotting import build_report, overlay_examples
from roadopt.runner import run_search, write_search


def receipt(config, evaluator, split):
    code = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config["_root"],
                          capture_output=True, text=True, check=False)
    return {
        **metadata(config, evaluator.data_hash, split), "backend": evaluator.backend,
        "revision": code.stdout.strip() or None, "python": platform.python_version(),
        "platform": platform.platform(), "matching_iou": config["matching_iou"],
        "ignore_coverage": config["ignore_coverage"],
        "cache_capture_seconds": evaluator.cache_info["capture_seconds"] if evaluator.cache_info else None,
    }


def same_experiment(actual, expected):
    return all(actual.get(key) == value for key, value in expected.items() if key != "revision")


def check(config):
    _, target, names, torch = setup(config)
    result = {"python": platform.python_version(), "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(), "device": config["device"],
            "class_count": len(names), "person_class_id": target,
            "ultralytics": config["ultralytics_version"], "weights_sha256": config["weights_sha256"],
            "baseline": config["baseline"], "class_names": names}
    save_json(project_path(config, "results_dir") / "environment.json", result)
    return result


def create_cache(config, split):
    samples, digest = load_split(config, split)
    frames, seconds = capture(config, samples)
    verification_start = perf_counter()
    validation = verify_cache(config, samples, frames)
    validation['seconds'] = perf_counter() - verification_start
    result = save_cache(config, split, metadata(config, digest, split), frames, seconds, validation)
    save_json(project_path(config, "results_dir") / f"cache_{split}.json", result)
    return {"split": split, "images": len(frames), "capture_seconds": seconds,
            "validated": validation["passed"],
            "backend": "verified_raw_cache" if validation["passed"] else "official_predict"}


def baseline(config, split, official=False):
    evaluator = Evaluator(config, split, official)
    c, t = [config["baseline"][key] for key in ("confidence", "nms_iou")]
    metrics, matches = evaluator.metrics(c, t, keep_matches=split == "dev")
    recall_min = max(0.0, metrics["recall"] - config["recall_slack"])
    result = {"provenance": receipt(config, evaluator, split), "recall_min": recall_min,
              "baseline_recall_minimum_met": metrics["recall"] >= config["min_baseline_recall"],
              "evaluation": asdict(evaluate_objective(c, t, metrics, recall_min))}
    root = project_path(config, "results_dir")
    if split == "dev":
        overlay_examples(matches, root / "dev" / "overlays")
    save_json(root / ("smoke.json" if split == "dev" else "baseline.json"), result)
    return result


def run_candidate_search(config, cli):
    name = cli.algorithm
    module_name = 'random_search' if name in {'random', 'ablation'} else name
    module = import_module(f'roadopt.algorithms.{module_name}')
    # 调用模板时直接暴露未实现状态，避免无意义地加载模型和数据。
    if name in {"ga", "bayesian", "pso", "sa"} and getattr(module, "TEMPLATE", False):
        module.run_search(None, {}, cli.seed)
    evaluator = Evaluator(config, "optimization", cli.official)
    search_config = dict(config["search"])
    if cli.budget is not None:
        search_config["budget"] = cli.budget
    if search_config["budget"] < 1:
        raise ValueError("Budget must be positive")
    if cli.grid_shape:
        search_config["grid_shape"] = cli.grid_shape
    c, t = [config["baseline"][key] for key in ("confidence", "nms_iou")]
    if not all(lo <= val <= hi for val, (lo, hi) in zip(
            (c, t), (search_config["confidence"], search_config["nms_iou"]), strict=True)):
        raise ValueError("B0 must be inside the shared search bounds")
    if name == "ablation":
        search_config["fixed_nms_iou"] = t
    root = project_path(config, "results_dir")
    baseline_path = root / "baseline.json"
    b0 = load_json(baseline_path) if baseline_path.is_file() else None
    provenance = receipt(config, evaluator, "optimization")
    if (not b0 or not same_experiment(b0["provenance"], provenance) or
            b0["evaluation"]["confidence"] != c or b0["evaluation"]["nms_iou"] != t or
            b0["recall_min"] != max(0.0, b0["evaluation"]["recall"] - config["recall_slack"])):
        b0 = baseline(config, "optimization", cli.official)
    if not b0["baseline_recall_minimum_met"]:
        raise ValueError("Baseline recall too low. Diagnose before optimization.")
    recall_min = max(0.0, b0["evaluation"]["recall"] - config["recall_slack"])
    if name == "bayesian":
        search_config["recall_min"] = recall_min
    result = run_search(name, module.run_search, lambda c, t: evaluator.evaluate(c, t, recall_min), search_config, cli.seed)
    output = root / name / str(cli.seed)
    write_search(output, result, {**provenance, "recall_min": recall_min}, search_config)
    if result.error:
        raise RuntimeError(f"{result.error}. See {output / 'runtime.json'}")
    return {"output": str(output), "best": asdict(result.best) if result.best else None,
            "seconds": result.runtime_seconds, "calls": len(result.trials), "recall_min": recall_min}


def freeze(config, sources):
    root = project_path(config, "results_dir")
    evaluator = Evaluator(config, "optimization")
    provenance = receipt(config, evaluator, "optimization")
    b0 = load_json(root / "baseline.json")
    if not same_experiment(b0["provenance"], provenance) or not b0["baseline_recall_minimum_met"]:
        raise ValueError("Run the current eligible optimization baseline before freezing parameters")
    runs = [{"id": "B0", **config["baseline"]}]
    for source in sources:
        if source.parent.name not in {"grid", "random", "ablation", "ga", "bayesian", "pso", "sa"}:
            raise ValueError(f"Supply results/<algorithm>/<seed> directories: {source}")
        record = load_json(source / "best_params.json")
        run_config = yaml.safe_load((source / "config.yaml").read_text())
        if not same_experiment(run_config, provenance):
            raise ValueError(f"Run provenance differs from current optimization experiment: {source}")
        if record["status"] == "feasible" and run_config["recall_min"] == b0["recall_min"]:
            runs.append({"id": f"{source.parent.name}/{source.name}", **record["params"]})
        else:
            raise ValueError(f"Cannot freeze an infeasible or incompatible run: {source}")
    lock = {
        "recall_min": b0["recall_min"], "optimization_sha256": provenance["data_sha256"],
        "weights_sha256": provenance["weights_sha256"],
        "test_manifest_sha256": sha256(project_path(config, "splits_dir") / "test.json"),
        "protocol": {key: config[key] for key in ("matching_iou", "ignore_coverage", "recall_slack",
                                                 "imgsz", "rect", "batch", "max_det")},
        "runs": runs,
    }
    save_json(root / "locked_params.json", lock)
    return lock


def final_test(config, lock_path):
    lock = load_json(lock_path)
    root = project_path(config, "results_dir")
    b0 = load_json(root / "baseline.json")
    if (lock["weights_sha256"] != config["weights_sha256"] or
            lock["optimization_sha256"] != b0["provenance"]["data_sha256"] or
            lock["recall_min"] != b0["recall_min"] or
            lock["test_manifest_sha256"] != sha256(project_path(config, "splits_dir") / "test.json") or
            any(config[key] != value for key, value in lock["protocol"].items())):
        raise ValueError("Locked experiment provenance differs from the current test protocol")
    evaluator = Evaluator(config, "test")
    evaluations = []
    for run in lock["runs"]:
        metrics, _ = evaluator.metrics(run["confidence"], run["nms_iou"])
        evaluations.append({"id": run["id"], "evaluation": asdict(evaluate_objective(
            run["confidence"], run["nms_iou"], metrics, lock["recall_min"]))})
    result = {"locked_params_sha256": sha256(lock_path), "recall_min": lock["recall_min"],
              "provenance": receipt(config, evaluator, "test"), "evaluations": evaluations}
    save_json(root / "test.json", result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    data = commands.add_parser("prepare-data")
    data.add_argument("--fetch", choices=SPLITS, nargs="+", default=["dev", "optimization"])
    data.add_argument("--label-zip", type=Path)
    data.add_argument("--image-zip", type=Path)
    verification = commands.add_parser("verify-data")
    verification.add_argument("--split", choices=SPLITS, nargs="+", default=["dev", "optimization"])
    for command in ("cache", "baseline", "smoke"):
        job = commands.add_parser(command)
        if command == "cache":
            job.add_argument("--split", choices=("dev", "optimization"), default="optimization")
        else:
            job.add_argument("--official", action="store_true")
    for name in ("search", "ablation"):
        job = commands.add_parser(name)
        if name == "search":
            job.add_argument("--algorithm", choices=("grid", "random", "ga", "bayesian", "pso", "sa"), required=True)
        else:
            job.set_defaults(algorithm="ablation")
        job.add_argument("--budget", type=int)
        job.add_argument("--seed", type=int, default=42)
        job.add_argument("--grid-shape", type=int, nargs=2)
        job.add_argument("--official", action="store_true")
    commands.add_parser("report")
    lock = commands.add_parser("lock")
    lock.add_argument("runs", type=Path, nargs="+")
    test = commands.add_parser("test")
    test.add_argument("--locked-params", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    handlers = {
        "check": lambda: check(config),
        "verify-data": lambda: verify_data(config, args.split),
        "prepare-data": lambda: prepare_data(config, args.fetch, args.label_zip, args.image_zip),
        "cache": lambda: create_cache(config, args.split),
        "baseline": lambda: baseline(config, "optimization", args.official),
        "smoke": lambda: baseline(config, "dev", args.official),
        "search": lambda: run_candidate_search(config, args),
        "ablation": lambda: run_candidate_search(config, args),
        "report": lambda: {"report": str(build_report(project_path(config, "results_dir"), config))},
        "lock": lambda: freeze(config, args.runs),
        "test": lambda: final_test(config, args.locked_params),
    }
    print(json.dumps(handlers[args.command](), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
