"""仅用已验证的开发集缓存演示同一组参数对不同画面的影响。"""
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from PIL import Image

from roadopt.charts import MUTED, label, page, save
from roadopt.evaluator import Evaluator
from roadopt.io import project_path, save_json
from roadopt.metrics import Outcome
from roadopt.reporting import NAMES


def counts(row):
    _, matches, missed = row
    return dict(tp=sum(m.outcome == Outcome.TP for m in matches),
                fp=sum(m.outcome == Outcome.FP for m in matches), fn=len(missed))


def select_pairs(before, after):
    improvements, difficult = [], []
    for left, right in zip(before, after, strict=True):
        sample = left[0]
        if sample.image_id != right[0].image_id:
            raise ValueError("开发集图像次序不同")
        a, b = counts(left), counts(right)
        removed = a["fp"] - b["fp"]
        if removed > 0 and set(right[2]) <= set(left[2]):
            improvements.append(((b["tp"] > 0, removed, b["tp"], len(sample.ground_truth)), left, right))
        if b["fn"] or b["fp"]:
            difficult.append(((b["fn"], len(sample.ground_truth), b["fp"]), left, right))
    result = {}
    for kind, candidates in [("improvement", improvements), ("limitation", difficult)]:
        used = {pair[0][0].image_id for pair in result.values()}
        available = [item for item in candidates if item[1][0].image_id not in used]
        if available:
            _, left, right = max(available, key=lambda item: item[0])
            result[kind] = left, right
    return result


def bounds(pair, width, height):
    boxes = list(pair[0][0].ground_truth)
    boxes.extend(m.detection.box for _, rows, _ in pair for m in rows if m.outcome != Outcome.IGNORED)
    left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
    right, bottom = max(b[2] for b in boxes), max(b[3] for b in boxes)
    w = min(width, max(280, (right-left)*1.25, (bottom-top)*2.45))
    h = min(height, max((bottom-top)*1.2, w/1.85))
    x = max(0, min(width-w, (left+right-w)/2))
    y = max(0, min(height-h, (top+bottom-h)/2))
    return x, x+w, y+h, y


def draw_case(pair, run, base, path):
    sample = pair[0][0]
    a, b = map(counts, pair)
    improved = path.name == "04_before_after"
    if improved:
        title = f"误检从 {a['fp']} 个降至 {b['fp']} 个，正确检出 {b['tp']} 人"
    elif b["fn"]:
        title = f"调整后仍有 {b['fn']} 人漏检，画面中共标注 {len(sample.ground_truth)} 名行人"
    else:
        title = f"调整后仍有 {b['fp']} 个误检框"
    fig = page("案例   /   开发集回放", title, f"KITTI     /     {sample.image_id}",
               f"同图同尺度，统计整幅画面。参数来自优化集的{NAMES.get(run.method, run.method)}（种子 {run.seed}），仅用于演示。")
    with Image.open(sample.image) as source:
        image = source.convert("RGB")
    window = bounds(pair, *image.size)
    for i, (row, params, stats) in enumerate(zip(pair, (base, run.best), (a, b))):
        x = .055 + i*.455
        truth_panel = not i and not improved
        heading = "人工标注" if truth_panel else ("默认参数" if not i else "搜索所得参数")
        detail = ("KITTI 行人标注" if truth_panel else
                  f"置信度 {params['confidence']:.3f}    NMS {params['nms_iou']:.3f}")
        label(fig, x, .726, heading, 18, bold=True)
        label(fig, x+.43, .726, detail, 14, MUTED, align="right")
        ax = fig.add_axes([x, .245, .43, .435])
        ax.imshow(image)
        ax.axis(window)
        ax.set_axis_off()
        _, matches, missed = row
        boxes = [(sample.ground_truth[j], "#FFDC4A", "--") for j in missed]
        boxes += [(m.detection.box, "#20F1BA" if m.outcome == Outcome.TP else "#FF5147", "-")
                  for m in matches if m.outcome != Outcome.IGNORED]
        if truth_panel:
            boxes = [(box, "#56CEFF", "-") for box in sample.ground_truth]
        for (x1, y1, x2, y2), color, style in boxes:
            rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, ec=color, lw=2.5, ls=style, fill=False)
            rect.set_path_effects([effects.withStroke(linewidth=4, foreground="#101B2B")])
            ax.add_patch(rect)
        if truth_panel:
            label(fig, x+.215, .18, f"标注行人  {len(sample.ground_truth)}", 18, "#136796", True, "center")
            continue
        if improved and not i:
            retained = {m.detection for m in pair[1][1] if m.outcome == Outcome.FP}
            removed = next(m.detection for m in matches
                           if m.outcome == Outcome.FP and m.detection not in retained)
            x1, y1, x2, y2 = removed.box
            center = (x1+x2)/2
            left_half = center < (window[0]+window[1])/2
            upper_half = y1 < (window[2]+window[3])/2
            ax.annotate(f"误检  {removed.confidence:.2f}", (center, y1 if upper_half else y2),
                        xytext=(.24 if left_half else .76, .92 if upper_half else .08),
                        textcoords="axes fraction", ha="center", va="center", color="white",
                        fontsize=13, bbox=dict(boxstyle="round,pad=.3", fc="#AB302A", ec="white"),
                        arrowprops=dict(arrowstyle="->", color="white", lw=2))
        for j, (name, key, color) in enumerate([("检出", "tp", "#007967"), ("误检", "fp", "#C03D30"),
                                                 ("漏检", "fn", "#996400")]):
            label(fig, x+.073+j*.144, .18, f"{name}  {stats[key]}", 18, color, True, "center")
    save(fig, path)
    return dict(image_id=sample.image_id, before=a, after=b, window_xyxy=[window[i] for i in (0, 3, 1, 2)])


def examples(cfg, runs, output, notes):
    candidates = [r for r in runs if r.best and r.method != "ablation"]
    if not candidates or not all(path.is_file() for path in (project_path(cfg, "weights"),
                                                             project_path(cfg, "cache_dir") / "dev.npz")):
        notes.append("缺少合格运行或本地开发集缓存，未生成案例")
        return
    run = min(candidates, key=lambda r: (r.best["fp_per_image"], -r.best["recall"], r.key))
    try:
        dev = Evaluator(cfg, "dev")
    except FileNotFoundError:
        notes.append("开发集文件不完整，未生成案例")
        return
    floor = min(cfg["baseline"]["confidence"], cfg["search"]["confidence"][0])
    if dev.frames is None or run.best["confidence"] < floor:
        notes.append("开发集缓存未通过验证，未生成案例")
        return
    pairs = select_pairs(*(dev.metrics(p["confidence"], p["nms_iou"], keep_matches=True)[1]
                           for p in (cfg["baseline"], run.best)))
    data = {"split": "dev", "data_sha256": dev.data_hash, "run": run.key, "baseline": cfg["baseline"],
            "params": {k: run.best[k] for k in cfg["baseline"]}, "cases": {}}
    for kind, name in (("improvement", "04_before_after"), ("limitation", "05_limitation")):
        if kind in pairs:
            data["cases"][kind] = draw_case(pairs[kind], run, cfg["baseline"], output / name)
        else:
            notes.append(f"未找到符合条件的开发集案例 {kind}")
    save_json(output / "cases.json", data)
