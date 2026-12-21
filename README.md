# YOLO11n 道路行人检测后处理优化

**[直接查看正式实验的 7 张图和完整记录](results/formal_2000/)** · [独立测试汇总表](results/formal_2000/03_正式数据表/独立测试集汇总.csv)。无需重跑。拉取后可在浏览器打开 `results/formal_2000/00_选图目录.html` 离线选图。

正式实验使用 [2000 张复现说明](docs/FORMAL_2000.md) 和 `main_2000.py`，五种方法为随机搜索、遗传算法、贝叶斯优化、粒子群和模拟退火。以下 180 张命令保留为前期历史配置，不能当作正式评测步骤。

课程小组项目。在公开 COCO 预训练 YOLO11n 上调整置信度和 NMS IoU，目标是在召回率降幅最多 1 个百分点的条件下，减少每张图平均误检数。模型权重固定，整个框架只做推理和后处理实验。

公共框架提供官方 KITTI 原始数据读取、NMS 前候选缓存、官方输出等价性核对、统一 TP/FP/FN 匹配、Grid/Random、固定 NMS 的配对消融、预算及 CSV 日志、真实图片叠框和结果图表。团队先审核评价口径和数据，再选择优化算法和分工。

## 安装

验证环境为 Linux x86_64、Python 3.11 和 CPU。以下命令均在仓库根目录运行。

    conda create -n yolo8-optimization-project python=3.11 pip
    conda activate yolo8-optimization-project
    python -m pip install -r requirements-lock.txt
    python -m pip install -e . --no-deps
    python -m pip check
    python -m pytest -q

在项目原开发机可以直接用已建环境。仓库名沿用团队选择，本阶段模型使用 YOLO11n。

    conda activate /home/flow/miniconda3/envs/yolo8-optimization-project

## 下载和验证真实样本

    python -m roadopt.cli check
    python -m roadopt.cli prepare-data
    python -m roadopt.cli verify-data
    python -m roadopt.cli smoke --official
    python -m roadopt.cli cache --split dev
    python -m roadopt.cli cache --split optimization
    python -m roadopt.cli baseline

check 下载并核对官方模型权重。prepare-data 优先读取提交在 splits 中的固定图片 ID，从 KITTI 官方 ZIP 分段提取同一批 120 张图。verify-data 对开发集和优化集的清单、图像和标注逐字节计算组合 SHA256，并与本次试跑核对。已有清单保持原样。团队测试集另有独立清单。若代理不支持分段读取，可以指定完整官方 ZIP。

    python -m roadopt.cli prepare-data --label-zip /path/data_object_label_2.zip --image-zip /path/data_object_image_2.zip

若网络不稳定，可重试并继续使用已下载的图片。团队复现所需的清单、官方下载脚本、依赖锁和组合 SHA256 随代码管理。数据、权重、候选缓存和原图叠框保存在本地。KITTI 数据版本和许可见官方入口。 [KITTI 官方数据及许可](https://www.cvlibs.net/datasets/kitti/)

| 文件或目录 | 内容 |
| --- | --- |
| data/kitti/training/image_2 | 原始数据样本图片 |
| data/kitti/training/label_2 | 官方 7481 张带标签训练图的标注 |
| weights/yolo11n.pt | 官方 COCO 预训练权重 |
| splits | 固定划分清单 |
| cache | NMS 前候选和对应的验证回执 |
| results/dev/overlays | 原图叠框，青色真值或 FN，绿色 TP，红色 FP，黄色忽略 |
| results/report | 指标表、统计、阈值折中图、网格热图和收敛曲线 |

## 基线和公平对照

    python -m roadopt.cli search --algorithm grid --seed 42
    for seed in 42 43 44; do
      python -m roadopt.cli search --algorithm random --seed "$seed"
      python -m roadopt.cli ablation --seed "$seed"
    done
    python -m roadopt.cli report

每次运行按 36 次评价调用计费。等价性对照通过时使用同一份 NMS 前候选缓存。缓存缺失、失效或对照失败时，程序回退到官方逐组预测，搜索运行时间会更长。要显式使用官方后端，可在 smoke、baseline、search、ablation 后加 --official。要指定不同的配置文件，把 --config 放在子命令前。

最终评测由集成负责人在正式方案冻结后执行。示例命令只演示接口，实际应传入所有要评价的已完成可行运行。

    python -m roadopt.cli lock results/grid/42 results/random/42
    python -m roadopt.cli prepare-data --fetch test
    python -m roadopt.cli test --locked-params results/locked_params.json
    python -m roadopt.cli report

## 课堂展示图

在已准备好搜索记录的项目根目录运行 `python present.py`，2000 张版本用 `python present.py --large`。只生成统计图可加 `--charts-only`。脚本独立读取已有日志，使用本机中文字体，不启动搜索或独立测试。原有 report 命令也会附带生成展示图。

打开 `results/report/presentation/` 或 `data/experiment_2000/results/report/presentation/`。重复生成会新建时间子目录，请以终端打印的位置为准。优先看 01 效果、02 收敛和 04 实例。[图表口径、答辩和案例选择](docs/PRESENTATION.md)

## 阅读材料

- [可行性报告](docs/FEASIBILITY.md)
- [开发报告](docs/DEVELOPMENT_REPORT.md)
- [实验协议](docs/EXPERIMENT_PROTOCOL.md)
- [算法接口](docs/ALGORITHM_API.md)
- [团队协作](docs/TEAM_GUIDE.md)

研究参考为道路目标检测项目的预训练基线和阈值误差分析。本项目独立实现公共框架。模型和数据来自官方发布。 [参考仓库](https://github.com/dan-hut88/yolo-road-user-detection/tree/ea9bdb69d61afd8c30526b4e7e51156f142ac255) · [YOLO11](https://docs.ultralytics.com/models/yolo11/) · [KITTI 官方 2D Object Detection](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2dobject)
