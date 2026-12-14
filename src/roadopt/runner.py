"""集中预算、评价调用、最优解与日志。"""
from dataclasses import asdict, dataclass, fields
import csv
import math
from pathlib import Path
from time import perf_counter

import yaml

from roadopt.io import save_json
from roadopt.objective import Evaluation, rank_key


@dataclass
class SearchResult:
    trials: list
    best: Evaluation | None = None
    runtime_seconds: float = 0.0
    error: str | None = None
    budget_rejections: int = 0


def run_search(algorithm, search_method, evaluate, search_config, seed):
    result = SearchResult([])
    seen = {}
    start = perf_counter()

    def evaluate_fn(confidence, nms_iou):
        if len(result.trials) >= search_config["budget"]:
            result.budget_rejections += 1
            raise RuntimeError("Candidate budget exhausted")
        trial_start = perf_counter()
        trial = {
            "algorithm": algorithm, "seed": seed, "trial": len(result.trials) + 1,
            "confidence": repr(confidence), "nms_iou": repr(nms_iou),
            "cache_hit": False, "status": "ok", "error": "",
        }
        try:
            c, t = float(confidence), float(nms_iou)
            key = (c, t)
            trial.update(confidence=c, nms_iou=t, cache_hit=key in seen)
            for parameter, value in zip(("confidence", "nms_iou"), key):
                lo, hi = search_config[parameter]
                if not math.isfinite(value) or not lo <= value <= hi:
                    raise ValueError(f"{parameter}={value} outside [{lo}, {hi}]")
            if key not in seen:
                seen[key] = evaluate(c, t)
            value = seen[key]
            trial.update(asdict(value))
            if value.feasible and (result.best is None or rank_key(value) < rank_key(result.best)):
                result.best = value
            return value
        except Exception as error:
            trial.update(status="failed", error=str(error))
            raise
        finally:
            trial.update(eval_seconds=perf_counter() - trial_start, elapsed_seconds=perf_counter() - start)
            result.trials.append(trial)

    try:
        search_method(evaluate_fn, dict(search_config), seed)
        if (len(result.trials) != search_config["budget"] or result.budget_rejections or
                any(row["status"] == "failed" for row in result.trials)):
            raise RuntimeError("Search ended without a complete successful budget")
    except Exception as error:
        result.error = f"{type(error).__name__}: {error}"
        result.best = None
    finally:
        result.runtime_seconds = perf_counter() - start
    return result


def write_search(root, result, metadata, search_config):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.yaml").write_text(yaml.safe_dump({**metadata, "search": search_config}, sort_keys=False))
    columns = ["algorithm", "seed", "trial", *[field.name for field in fields(Evaluation)],
               "eval_seconds", "elapsed_seconds", "cache_hit", "status", "error"]
    with (root / "trials.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(result.trials)
    status = "error" if result.error else ("feasible" if result.best else "no_feasible_candidate")
    params = None
    if result.best:
        params = {"confidence": result.best.confidence, "nms_iou": result.best.nms_iou}
    save_json(root / "best_params.json", {"status": status, "params": params})
    save_json(root / "best_optimization_metrics.json", asdict(result.best) if result.best else None)
    calls = len(result.trials)
    hits = sum(row["cache_hit"] for row in result.trials)
    save_json(root / "runtime.json", {
        "status": status, "error": result.error, "seconds": result.runtime_seconds,
        "calls": calls, "cache_hits": hits, "budget_rejections": result.budget_rejections,
        "distinct_successful_candidates": sum(row["status"] == "ok" and not row["cache_hit"] for row in result.trials),
    })
