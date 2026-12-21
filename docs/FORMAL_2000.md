# YOLO11n 道路行人检测阈值优化

正式协议 formal-2000-v1。团队决定沿用 2000 张配置、种子与预算，主比较精简为 Random、GA、BO、PSO、SA。前期的网格和固定 NMS 不进入正式汇总。冻结前对照相同候选的有约束和无约束选择，检验召回约束作用。正式结果统一在 Linux CPU 重新得到，不拼接不同计算机的历史汇总。

## 查看提交结果

报告为 6 页 PDF，展示材料为 6 页 PowerPoint。结果目录包含 15 轮逐次 trials.csv、最佳参数、配置与计时。baseline.json 是优化集基线，locked_params.json 记录先锁定的参数，test.json 是独立评测。audit/verified.json 汇总两套基线和均值，audit/control.csv 保存取消召回约束的同批候选对照，audit/efficiency.csv 记录首次可行、首次超过基线、首次达到最终最低误检的评价序号。report/presentation 下的 summary.csv 对应优化集，test_summary.csv 对应测试集。后者 feasible 采用锁定下限，within_baseline_slack 按测试集自身基线减 1 个百分点计算，两列分母均为锁定数。

## 独立复现

在解压后的 code 目录使用一个干净的 Python 3.11 虚拟环境。需要中文字体（如 Noto Sans CJK）和可访问 KITTI 及 GitHub 的网络。依赖见 requirements-lock.txt。以下命令从空的实验输出目录开始，独立于随包提供的历史实验记录。

```bash
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python -m pytest -q
python main_2000.py check
python main_2000.py prepare
python main_2000.py search
python formal_summary.py
python main_2000.py final
python formal_summary.py
```

使用原始 KITTI 2D 标签和图像，按种子 2026 生成与随包清单相同的编号；随包提供固定的三份清单，无需重新采样。首次运行下载公开 YOLO11n 权重和分段图片，不训练。prepare 只取开发和优化数据。核对基线、调用次数和 15 轮记录后执行一次 final，先锁定再取 400 张测试图。缺少可行解的运行保留失败信息，不在测试集补选。禁止根据测试结果回头调参。独立测试完成后 final 拒绝重复调用。运行时间以网络为主，建议预留 1 到 2 小时，内存与设备负荷会影响速度。

结果位于 code/data/experiment_2000/results。只重绘统计图用 `python present.py --large --charts-only`，如需开发集对比图，保留本地缓存并去掉 --charts-only。重复生成将使用新的时间子目录。分发包不含原始图片、权重、候选缓存和环境文件。报告及幻灯片采用 KITTI 街景作为实验插图。

数据与权重来源见 https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2dobject 和 https://docs.ultralytics.com/models/yolo11/ 。开发集用于案例分析，优化及测试集的图像 ID 互斥。课程评分使用自定义行人匹配规则，不能直接和 KITTI 官方榜单比较。
