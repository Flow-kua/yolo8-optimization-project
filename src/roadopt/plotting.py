"""真实叠框、优化曲线和指标表。"""
import csv
from math import isclose
import os
from pathlib import Path
from statistics import mean, stdev

from PIL import Image, ImageDraw
import yaml

from roadopt.io import load_json, save_json
from roadopt.metrics import Outcome


COLORS = {Outcome.TP: "#22c55e", Outcome.FP: "#fb5b5b", Outcome.IGNORED: "#ffda52"}


def overlay_examples(matches, path, limit=8):
    path.mkdir(parents=True, exist_ok=True)
    first = [next((row for row in matches if condition(row)), None) for condition in (
        lambda row: any(match.outcome == Outcome.FP for match in row[1]),
        lambda row: bool(row[2]),
        lambda row: len(row[0].ground_truth) >= 2,
        lambda row: not row[0].ground_truth,
        lambda row: any(match.outcome == Outcome.TP for match in row[1]),
    )]
    selected = {row[0].image_id: row for row in first + matches if row is not None}
    for image_id, (sample, detections, missed) in list(selected.items())[:limit]:
        with Image.open(sample.image) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        for box in sample.ground_truth:
            draw.rectangle(box, outline="#54caff", width=2)
        for idx in missed:
            x, y, _, _ = sample.ground_truth[idx]
            draw.text((x, y), "FN", fill="#54caff", stroke_width=1, stroke_fill="black")
        for match in detections:
            box = match.detection.box
            color = COLORS[match.outcome]
            draw.rectangle(box, outline=color, width=2)
            draw.text((box[0], max(0, box[1] - 12)), f"{match.outcome.upper()} {match.detection.confidence:.2f}",
                      fill=color, stroke_width=1, stroke_fill="black")
        draw.text((8, 8), "Cyan: GT/FN   Green: TP   Red: FP   Yellow: ignored",
                  fill="white", stroke_width=2, stroke_fill="black")
        image.save(path / f"{image_id}.png")


def build_report(root, config=None):
    root = Path(root)
    os.environ.setdefault("MPLCONFIGDIR", str(root.parent / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    scenarios = sorted((path.parent for path in root.glob("*/*/trials.csv")))
    if config and "methods" in config:
        scenarios = [path for path in scenarios if path.parent.name in config["methods"]]
    if not scenarios:
        raise ValueError("No real trials found. Run grid, random or ablation first.")
    report = root / "report"
    report.mkdir(parents=True, exist_ok=True)
    efficiency = []
    records = []
    baseline = load_json(root / "baseline.json") if (root / "baseline.json").is_file() else None
    if baseline:
        records.append({"algorithm": "B0", "seed": "", "status": "baseline", **baseline["evaluation"]})
    fig, axis = plt.subplots(figsize=(8.2, 4.7), layout="constrained")
    lines = 0
    for path in scenarios:
        method, seed = path.parent.name, path.name
        run = load_json(path / "runtime.json")
        best = load_json(path / "best_optimization_metrics.json")
        records.append({"algorithm": method, "seed": seed, "status": run["status"], **(best or {})})
        best_so_far = float("nan")
        calls, curve = [], []
        with (path / "trials.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        # 每行对应一次运行。没有可行解时保留空值。
        valid = [r for r in rows if r["status"] == "ok" and r["feasible"] == "True"]
        base = baseline["evaluation"] if baseline else None
        meta = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
        keys = ("data_sha256", "weights_sha256", "matching_iou", "ignore_coverage")
        comparable_run = (base and best and meta["recall_min"] == baseline["recall_min"]
                          and all(meta[k] == baseline["provenance"][k] for k in keys))
        efficiency.append({
            "method": method, "seed": seed, "status": run["status"],
            "evaluations": len(rows), "seconds": run["seconds"],
            "feasible_ratio": len(valid) / len(rows) if rows else None,
            "first_feasible": valid[0]["trial"] if valid else None,
            "best_fp_image": best["fp_per_image"] if best else None,
            "recall_drop_pp": 100 * (base["recall"] - best["recall"]) if comparable_run else None,
            "fp_reduction_pct": (100 * (1 - best["fp_per_image"] / base["fp_per_image"])
                                 if comparable_run and base["fp_per_image"] else None),
        })
        for trial in rows:
            if trial["status"] == "ok" and trial["feasible"] == "True":
                fp = float(trial["fp_per_image"])
                best_so_far = min(best_so_far, fp) if np.isfinite(best_so_far) else fp
            calls.append(int(trial["trial"]))
            curve.append(best_so_far)
        if np.isfinite(curve).any():
            axis.step(calls, curve, where="post", label=f"{method}/{seed}")
            lines += 1
        if method == "grid" and rows and all(row["status"] == "ok" for row in rows):
            heatmap(rows, report / "grid_heatmap.png", plt, np)
            grid_config = yaml.safe_load((path / "config.yaml").read_text())
            comparable = ("data_sha256", "weights_sha256", "matching_iou", "ignore_coverage")
            if (baseline and grid_config["recall_min"] == baseline["recall_min"] and
                    all(grid_config[key] == baseline["provenance"][key] for key in comparable)):
                threshold_tradeoff(rows, baseline, report / "threshold_tradeoff.png", plt)
    if lines:
        axis.set(xlabel="Objective evaluations", ylabel="Best feasible FP / image",
                 title="Pilot experiment on the optimization split")
        axis.legend(fontsize=7, ncols=2)
        axis.grid(alpha=0.2)
        fig.savefig(report / "search_curves.png", dpi=160)
    plt.close(fig)
    final = root / "test.json"
    if final.is_file():
        for row in load_json(final)["evaluations"]:
            records.append({"algorithm": f"test/{row['id']}", "seed": "", "status": "locked-test",
                            **row["evaluation"]})
    columns = list(dict.fromkeys(key for row in records for key in row))
    with (report / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    repeats = {}
    for method in sorted({row["algorithm"] for row in records} - {"B0"}):
        if method.startswith("test/"):
            continue
        rows = [row for row in records if row["algorithm"] == method]
        success = [row for row in rows if row["status"] == "feasible"]
        repeat = {"runs": len(rows), "feasible_runs": len(success), "feasible_rate": len(success) / len(rows)}
        for metric in ("fp_per_image", "recall", "precision", "f1"):
            data = [row[metric] for row in success]
            repeat[metric] = {"mean": mean(data) if data else None, "sample_std": stdev(data) if len(data) > 1 else None}
        repeats[method] = repeat
    save_json(report / "repeats.json", repeats)
    with (report / "efficiency.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(efficiency[0]))
        writer.writeheader()
        writer.writerows(efficiency)
    if config is not None:
        import warnings
        from roadopt.presentation import build_presentation
        # 组员可能只带搜索日志、没有中文字体或开发集。原报告仍可独立使用。
        try:
            build_presentation(config)
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            warnings.warn(f"原报告已生成，展示报告未完成。请用 present.py 检查：{exc}", stacklevel=2)
    return report


def heatmap(rows, destination, plt, np):
    conf = sorted({float(row["confidence"]) for row in rows})
    nms = sorted({float(row["nms_iou"]) for row in rows})
    values = np.full((len(nms), len(conf)), np.nan)
    for row in rows:
        if row["feasible"] == "True":
            values[nms.index(float(row["nms_iou"])), conf.index(float(row["confidence"]))] = float(row["fp_per_image"])
    if np.isnan(values).all():
        return
    fig, axis = plt.subplots(figsize=(6.5, 4.2), layout="constrained")
    color = plt.get_cmap("viridis").with_extremes(bad="#dadada")
    plot = axis.imshow(values, origin="lower", cmap=color, aspect="auto")
    axis.set(xlabel="Confidence threshold", ylabel="NMS IoU threshold",
             title="Grid FP / image (gray = infeasible)")
    axis.set_xticks(range(len(conf)), [f"{x:.2f}" for x in conf])
    axis.set_yticks(range(len(nms)), [f"{x:.2f}" for x in nms])
    fig.colorbar(plot, ax=axis, label="FP / image")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def threshold_tradeoff(rows, baseline, destination, plt):
    b0 = baseline["evaluation"]
    nms = b0["nms_iou"]
    fixed_nms = sorted((row for row in rows if isclose(float(row["nms_iou"]), nms, abs_tol=1e-10)),
                       key=lambda row: float(row["confidence"]))
    if len(fixed_nms) < 2:
        return
    from matplotlib import font_manager, rc_context

    families = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in ("Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "Droid Sans Fallback") if name in families), None)
    title, x_label, recall_label, fp_label, measures, default, floor = (
        (f"KITTI 优化集｜固定 NMS IoU = {nms:.2f}", "置信度阈值", "召回率", "每张图误检数",
         "实测阈值", "默认配置 B0", "试跑召回下限") if font else
        (f"KITTI optimization split · fixed NMS IoU = {nms:.2f}", "Confidence threshold", "Recall",
         "False positives / image", "Measured thresholds", "Default B0", "Pilot recall floor")
    )
    confidence = [float(row["confidence"]) for row in fixed_nms]
    with rc_context({"font.family": ["DejaVu Sans", font]} if font else {}):
        fig, (recall, fp) = plt.subplots(2, 1, figsize=(7.6, 6.0), sharex=True, layout="constrained")
        fig.suptitle(title)
        for axis, key, label, color in ((recall, "recall", recall_label, "#41669a"),
                                        (fp, "fp_per_image", fp_label, "#906036")):
            axis.plot(confidence, [float(row[key]) for row in fixed_nms], "o-", color=color, label=measures)
            axis.scatter(b0["confidence"], b0[key], color="#171724", marker="D", s=44, zorder=3, label=default)
            axis.set_ylabel(label)
            axis.grid(alpha=0.2)
        recall.axhline(baseline["recall_min"], color="#b63d57", linestyle="--", label=floor)
        recall.legend(loc="best", fontsize=8)
        fp.set_xlabel(x_label)
        fig.savefig(destination, dpi=160)
        plt.close(fig)
