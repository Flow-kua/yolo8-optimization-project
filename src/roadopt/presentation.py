"""只读取已有实验记录，增加适合课堂展示的汇总和图表。"""
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from roadopt.io import load_json, project_path, save_json
from roadopt.reporting import group_summary, read_runs, run_statistics, test_summary, write_table


def build_presentation(cfg, *, cases=True, destination=None):
    import matplotlib
    matplotlib.use("Agg")
    from roadopt import charts

    root = project_path(cfg, "results_dir")
    baseline = load_json(root / "baseline.json")
    base, floor = baseline["evaluation"], baseline["recall_min"]
    runs, notes = read_runs(root, cfg, baseline)
    if not runs:
        raise ValueError("没有可比较的记录。" + " ".join(notes))
    groups = defaultdict(list)
    for run in runs:
        groups[run.method].append(run)
    values = {method: [r.best for r in members if r.best] for method, members in groups.items()}
    summary = group_summary(values, base, floor, cfg)
    output = Path(destination) if destination else root / "report" / "presentation"
    if output.exists():
        output = output / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    write_table(output / "summary.csv", summary)
    write_table(output / "runs.csv", [run_statistics(r, base["fp_per_image"]) for r in runs])
    context = f"KITTI 优化集   /   {base['images']} 张   /   每轮 {cfg['search']['budget']} 次评价"
    with charts.theme():
        charts.performance(summary, context, output / "01_performance")
        charts.convergence(groups, cfg, base["fp_per_image"], context, output / "02_convergence")
        charts.tradeoff(runs, base, floor, context, output / "03_tradeoff")
        charts.stability(groups, context, output / "08_stability")
        charts.ablation(groups, context, output / "09_ablation")
        if "grid" in groups and groups["grid"][0].trials:
            charts.heatmap(groups["grid"][0], context, output / "06_grid")
        if cases:
            from roadopt.cases import examples
            examples(cfg, runs, output, notes)
        if (root / "test.json").is_file():
            tested = test_summary(root, baseline, cfg)
            write_table(output / "test_summary.csv", tested)
            charts.performance(tested, f"KITTI 测试集   /   {cfg['split_sizes']['test']} 张   /   锁定下限 {floor:.2%}",
                               output / "07_test", test=True)
    save_json(output / "sources.json", dict(provenance=baseline["provenance"], recall_min=floor,
                                            runs=[r.key for r in runs], notes=notes))
    for note in notes:
        print(note)
    print(f"展示报告已保存至 {output}")
    return output
