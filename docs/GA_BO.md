# 行人检测阈值优化 · GA 与贝叶斯优化

本次保留原项目的 Grid、Random、评价函数和数据划分。开发、优化、测试各 60 张。使用同一份优化集基线，要求召回率下降不超过 1 个百分点，在达标的候选中选每张图误检数最低的参数。优化集共有 31 个行人标注，少检测一个就会下降约 3.23 个百分点，因此 TP 不能低于基线。

## 运行方法

在仓库根目录使用 Python 3.11，按原 README 安装项目并准备数据、验证缓存和基线。更新依赖后运行：

```bash
python -m pip install -r requirements-lock.txt
python main.py
```

默认只运行 GA 和贝叶斯优化。也可以分别执行 python main.py ga 和 python main.py bayesian。原来的 Grid、Random 和固定 NMS 对照实验仍按 README 运行。每个随机算法运行 42、43、44 三个种子，每次 36 次评价。已有结果默认不覆盖，备份后可用 --rerun。汇总已有结果用 python main.py report。不同环境测得的时间不宜直接比较。

## 搜索方法

- GA 先随机评价 6 个点，之后每轮生成 6 个新点。用二元锦标赛选择父代，以 0.8 的概率交叉，每个变量以 0.2 的概率变异。父代和子代一起排序，留下前 6 个。
- BO 用相同的 6 个初始点。用高斯过程预测召回率和每张图误检数。还没有可行解时优先找达标概率高的点；有可行解后，用期望改进量乘以达标概率选点。每轮预测 1024 个候选，只实际评价一个。
- 两种方法都通过 runner 的 evaluate_fn 评价，初始点计入预算。没有可行解的运行保留记录，不用不达标的结果补齐。

## 查看结果

results/ga 和 results/bayesian 中的 trials.csv 保留全部候选。results/report/efficiency.csv 中每行对应一次运行。feasible_ratio 为达标候选比例，first_feasible 为首次达标的评价序号，seconds 为搜索耗时。recall_drop_pp 为召回率下降的百分点数，fp_reduction_pct 为相对基线的误检降低百分比。基线误检为零时降低率留空。

确定方案后由一名组员按原 README 锁定所有可行运行，包含 ga 和 bayesian，再做一次独立测试。批量入口不会自动使用测试集。
