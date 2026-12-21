# KITTI 2000 张独立配置

正式协议 formal-2000-v1 见 [正式复现与提交包说明](FORMAL_2000.md)。默认 main.py 仍使用 180 张。main_2000.py 使用独立目录和同一模型、评价函数。按行人数分层抽样，种子 2026，开发 200 张、优化 1400 张、测试 400 张。不要合并两套数据的结果。

在仓库根目录使用 Python 3.11，执行以下命令。

```bash
python -m pip install -r requirements-lock.txt
python main_2000.py check
python main_2000.py prepare
python main_2000.py search
python formal_summary.py
```

check 只检查设置。prepare 下载开发和优化图片，记录校验值，验证缓存并重新计算基线。search 执行 Random、GA、BO、PSO 和 SA，每次 36 组参数，共 15 轮。重新执行时跳过经检查已完成的种子。formal_summary.py 检查搜索完整性和共同初始化，汇总同候选对照，最终测试完成后再运行一次以补充测试统计。

输出在 data/experiment_2000/results/report。不要提交原图、缓存、模型权重或整个 data 目录。各成员需核对 splits 中的图片编号和 results 中的 optimization_data.json。确认参数后由一名组员执行 python main_2000.py final。此步骤先锁定参数，再下载并评价测试图片。
