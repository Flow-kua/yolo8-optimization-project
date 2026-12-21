# KITTI 2000 张独立配置

先合入 GA 与贝叶斯优化的公共改动。默认的 main.py 和原有配置仍使用 180 张。本目录的 main_2000.py 另建数据目录，模型权重与评价函数保持一致。按行人数分层抽样，种子 2026，开发 200 张、优化 1400 张、测试 400 张。不要合并两套数据的结果。

在仓库根目录使用 Python 3.11，执行以下命令。

```bash
python -m pip install -r requirements-lock.txt
python main_2000.py check
python main_2000.py prepare
python main_2000.py search
```

check 只检查设置。prepare 下载开发和优化图片，记录校验值，验证缓存并重新计算基线。search 执行 Grid、Random、GA、BO 和固定 NMS 对照，每次 36 组参数。重新执行时跳过经检查已完成的种子。

输出在 data/experiment_2000/results/report。不要提交原图、缓存、模型权重或整个 data 目录。各成员需核对 splits 中的图片编号和 results 中的 optimization_data.json。确认参数后由一名组员执行 python main_2000.py final。此步骤先锁定参数，再下载并评价测试图片。
