"""16:9 课堂演示图。数字和标题均来自本轮日志。"""
from collections import Counter

import matplotlib.pyplot as plt
from matplotlib import font_manager, rc_context
import numpy as np

from roadopt.reporting import NAMES, mean_curve

INK, MUTED, LINE = "#122944", "#50647C", "#DFE7EE"
TEAL, BLUE, RED = "#007E70", "#3167BB", "#BE4839"
PALETTE = ["#3771BC", "#008374", "#D88316", "#7955B0", "#BF4962", "#417B8B", "#775038"]


def theme():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next((name for name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei",
                                  "PingFang SC", "Droid Sans Fallback", "SimHei") if name in installed), None)
    if not cjk:
        raise RuntimeError("展示图需要中文字体，例如 Noto Sans CJK")
    return rc_context({"font.family": ["DejaVu Sans", cjk], "axes.unicode_minus": False,
                       "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": MUTED,
                       "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 15})


def label(fig, x, y, text, size=15, color=INK, bold=False, align="left"):
    fig.text(x, y, text, fontsize=size, color=color, weight="bold" if bold else "normal",
             va="center", ha=align)


def page(section, title, context, footer):
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    label(fig, .055, .932, section, 15, TEAL, True)
    label(fig, .945, .932, context, 15, MUTED, align="right")
    label(fig, .055, .841, title, 29, bold=True)
    fig.add_artist(plt.Line2D([.055, .945], [.108, .108], transform=fig.transFigure, color=LINE))
    label(fig, .055, .057, footer, 14, MUTED)
    return fig


def save(fig, path):
    try:
        for suffix in (".png", ".pdf"):
            fig.savefig(path.with_suffix(suffix), dpi=120)
    finally:
        plt.close(fig)


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LINE)


def display(number, template):
    return template.format(number) if number is not None else "—"


def performance(rows, context, path, *, test=False):
    eligible = [r for r in rows[1:] if r["planned"] == r["feasible"] and r["included"] == r["planned"]]
    lowest = min((r["fp_per_100"] for r in eligible), default=None)
    title = "相同预算下，各方法能减少多少误检？" if not test else "锁定参数后，在独立测试集上表现如何？"
    if eligible and rows[0]["fp_per_100"] and lowest < rows[0]["fp_per_100"]:
        title = f"每百张图的平均误检从 {rows[0]['fp_per_100']:.1f} 个降至 {lowest:.1f} 个"
    note = ("测试集计入全部锁定结果，达标按锁定下限判断。降幅相对测试集默认参数。" if test else
            "仅对有可行解的运行求均值，达标列以计划次数为分母。")
    fig = page("独立测试" if test else "01   /   优化效果", title, context,
               note + "  细线为一个样本标准差。")
    for x, name in zip((.055, .228, .675, .79, .907), ("参数方案", "每百张图误检数  ↓", "误检降幅", "召回率", "达标")):
        label(fig, x, .732, name, 15, MUTED, align="center" if x > .6 else "left")
    width = .557
    limit = max((r["fp_per_100"] or 0) + 100 * (r["fp_per_image_std"] or 0) for r in rows) or 1
    ax = fig.add_axes([.055, .146, width, .54], xlim=(0, 1), ylim=(len(rows)-.5, -.5))
    ax.axis("off")
    for i, r in enumerate(rows):
        value = r["fp_per_100"]
        highlighted = r in eligible and value == lowest and value < rows[0]["fp_per_100"]
        color = TEAL if highlighted else ("#8193A9" if not i else BLUE)
        y = .686 - (i+.5)*.54/len(rows)
        label(fig, .055, y, r["name"], 17, color if highlighted else INK, True)
        if value is not None:
            length = .57 * value / limit
            err = .57 * 100 * (r["fp_per_image_std"] or 0) / limit
            ax.barh(i, length, left=.31, height=.38, color=color)
            if err:
                ax.errorbar(.31+length, i, xerr=err, color=INK, capsize=5, lw=2)
            ax.text(.325+length+err, i, f"{value:.1f}", va="center", weight="bold", fontsize=16)
        else:
            ax.text(.31, i, "没有可行结果", color=RED, va="center")
        label(fig, .675, y, display(r["fp_reduction_pct"], "{:.1f}%") if i else "—",
              17, color if highlighted else INK, highlighted, "center")
        label(fig, .79, y, display(r["recall"], "{:.2%}"), 16, align="center")
        label(fig, .907, y, f"{r['feasible']}/{r['planned']}" if i else "基线", 16,
              TEAL if r["feasible"] == r["planned"] else RED, align="center")
    save(fig, path)


def convergence(groups, cfg, base, context, path):
    budget = cfg["search"]["budget"]
    curves = {}
    for method, runs in groups.items():
        expected = 1 if method == "grid" else len(cfg["search"]["seeds"])
        if len(runs) == expected and all(r.status == "feasible" for r in runs):
            curves[method] = np.array(list(mean_curve(runs)), dtype=float) * 100
    if not curves:
        return
    fig = page("02   /   搜索过程", "同样的评价次数下，哪种方法更快减少误检？", context,
               "每条线从所有计划运行都找到合格参数时开始。只画完整达标的方法，纵轴越低越好。")
    label(fig, .078, .736, "截至当次的最少误检数，按每百张图折算后取平均", 16, MUTED)
    ax = fig.add_axes([.092, .24, .58, .445])
    style(ax)
    ax.set_xlabel("累计评价次数", labelpad=10)
    ax.set_xlim(1, max(2, budget))
    ax.set_xticks(np.unique(np.linspace(0, budget, 7, dtype=int).clip(min=1)))
    ax.set_ylim(0, max([100*base, *(np.nanmax(c) for c in curves.values()), .1])*1.08)
    ax.axhline(100*base, color=MUTED, ls="--", lw=2)
    order = sorted(curves, key=lambda k: curves[k][-1])
    for i, method in enumerate(order):
        color = PALETTE[i % len(PALETTE)]
        curve = curves[method]
        ax.step(range(1, budget+1), curve, where="post", color=color, lw=3)
        ax.plot(budget, curve[-1], "o", color=color, ms=7, clip_on=False)
    label(fig, .725, .736, "方法", 15, MUTED)
    label(fig, .944, .736, f"第 {budget} 次", 15, MUTED, align="right")
    for i, method in enumerate(order + ["B0"]):
        color = MUTED if method == "B0" else PALETTE[i % len(PALETTE)]
        final = 100*base if method == "B0" else curves[method][-1]
        y = .655-i*min(.094, .455/len(order))
        label(fig, .725, y, NAMES.get(method, method), 16, color, True)
        label(fig, .944, y, f"{final:.1f}", 17, color, True, "right")
    save(fig, path)


def tradeoff(runs, base, floor, context, path):
    points = Counter((100*float(t["fp_per_image"]), 100*float(t["recall"]))
                     for run in runs for t in run.trials)
    if not points:
        return
    fig = page("03   /   约束与取舍", "误检更少的参数，为什么有时不能选？", context,
               "每个点代表一种检测结果，重复结果合并。左上方更好，虚线以下的参数不满足召回率要求。")
    ax = fig.add_axes([.122, .235, .79, .46])
    style(ax)
    x, y = np.array(list(points)).T
    ax.scatter(x, y, s=85, color=np.where(y >= floor*100, BLUE, RED), alpha=.75, edgecolor="white")
    ax.scatter(base["fp_per_image"]*100, base["recall"]*100, s=190, marker="D",
               color=INK, label="默认参数", zorder=4, edgecolor="white")
    best = min((r.best for r in runs if r.best), key=lambda b: (b["fp_per_image"], -b["recall"]), default=None)
    if best:
        ax.scatter(100*best["fp_per_image"], 100*best["recall"], s=400, marker="o", facecolor="none",
                   edgecolor=TEAL, lw=3, label="单次最佳可行结果", zorder=5)
    ax.axhline(100*floor, color=RED, ls="--", lw=2, label=f"召回下限 {floor:.2%}")
    low, high = ax.get_ylim()
    ax.axhspan(low, 100*floor, color="#FFF1ED", zorder=-1)
    ax.set_ylim(low, high)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.005), frameon=False, ncol=3)
    ax.set(xlabel="每百张图误检数", ylabel="召回率 (%)")
    save(fig, path)


def heatmap(grid, context, path):
    xs = sorted({float(t["confidence"]) for t in grid.trials})
    ys = sorted({float(t["nms_iou"]) for t in grid.trials}, reverse=True)
    values = np.full((len(ys), len(xs)), np.nan)
    for row in grid.trials:
        if row["feasible"] == "True":
            values[ys.index(float(row["nms_iou"])), xs.index(float(row["confidence"]))] = float(row["fp_per_image"])*100
    if not np.isfinite(values).any():
        return
    fig = page("附图   /   网格搜索", "哪些阈值组合能兼顾误检和召回？", context,
               "格内数字为每百张图误检数，颜色越深越好。灰格表示召回未达标，描边标出并列最优的格子。")
    ax = fig.add_axes([.17, .235, .7, .49])
    cmap = plt.get_cmap("Blues_r").with_extremes(bad="#EEF1F6")
    limit = np.nanmax(values) or 1
    ax.imshow(values, cmap=cmap, aspect="auto", vmin=0, vmax=limit*1.12)
    ax.set_xticks(range(len(xs)), [f"{x:.2f}" for x in xs])
    ax.set_yticks(range(len(ys)), [f"{y:.2f}" for y in ys])
    ax.set(xlabel="置信度阈值", ylabel="NMS IoU 阈值")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    for (i, j), v in np.ndenumerate(values):
        best = v == np.nanmin(values)
        ax.add_patch(plt.Rectangle((j-.49, i-.49), .98, .98, fill=False, ec="#28CCAD" if best else "white",
                                   lw=3 if best else 1))
        ax.text(j, i, "×" if np.isnan(v) else f"{v:.1f}", ha="center", va="center",
                color="white" if v < limit*.58 else MUTED, fontsize=min(17, 108/max(len(xs), len(ys))))
    save(fig, path)


def stability(groups, context, path):
    from statistics import mean

    rows = [(method, [r for r in runs if r.best]) for method, runs in groups.items() if any(r.best for r in runs)]
    if not rows:
        return
    fig = page("附图   /   重复实验", "不同种子下的结果波动与搜索耗时", context,
               "每个点代表一次可行运行，黑线标出均值。耗时不含生成缓存，仅供同一设备和环境下参考。")
    for j, title in enumerate(("每百张图误检数", "搜索用时（秒）")):
        ax = fig.add_axes([.18+j*.42, .21, .335, .465])
        style(ax)
        ax.set_title(title, fontsize=17, pad=18)
        for i, (_, runs) in enumerate(rows):
            numbers = [r.seconds if j else 100*r.best["fp_per_image"] for r in runs]
            delta = .085*(np.arange(len(runs))-(len(runs)-1)/2)
            ax.scatter(numbers, i+delta, s=96, color=BLUE if j else TEAL, alpha=.85)
            ax.plot([mean(numbers)]*2, [i-.21, i+.21], color=INK, lw=3)
        ax.set_ylim(len(rows)-.5, -.5)
        ax.set_xlim(left=0)
        ax.set_yticks(range(len(rows)), ["" if j else NAMES.get(k, k) for k, _ in rows])
    save(fig, path)


def ablation(groups, context, path):
    fixed = {r.seed: r for r in groups.get("ablation", []) if r.best}
    pairs = [(r, fixed[r.seed]) for r in groups.get("random", []) if r.best and r.seed in fixed
             and [float(t["confidence"]) for t in r.trials] ==
                 [float(t["confidence"]) for t in fixed[r.seed].trials]]
    if not pairs:
        return
    fig = page("附图   /   消融对照", "多调一个 NMS 阈值，误检一定更少吗？", context,
               "按相同种子配对，两组使用完全相同的置信度序列。只比较两边都达标的运行，数字为整批图片的误检框数。")
    ax = fig.add_axes([.16, .22, .725, .46])
    style(ax)
    y = np.arange(len(pairs))
    for j, (title, color) in enumerate((("联合搜索", TEAL), ("固定 NMS", BLUE))):
        bars = ax.barh(y+(j-.5)*.31, [p[j].best["fp"] for p in pairs], .27, color=color, label=title)
        ax.bar_label(bars, padding=8, fontsize=16, color=INK)
    ax.set_yticks(y, [f"种子 {r.seed}" for r, _ in pairs])
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False, ncol=2)
    save(fig, path)
