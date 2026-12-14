# 可行性验证

结论：可以在现有 CPU 上开展 YOLO11n 行人后处理优化。模型在真实样本上有可用于阈值搜索的非零检出，但默认 Recall 只有约 39%–46%。这套实验适合比较工作点，需要扩大独立样本后才能评价泛化能力。

## 上游和环境

- 参考仓库主分支快照为 ea9bdb69d61afd8c30526b4e7e51156f142ac255。已检查数据说明、依赖及两个 Notebook。预训练基线使用 YOLO11n，阈值分析提供误检和漏检对照思路。上游使用课程提供的 KITTI 衍生数据，未随 Git 分发图像或训练权重。仓库根目录未发现明确许可证，公共框架使用独立实现。 [固定上游快照](https://github.com/dan-hut88/yolo-road-user-detection/tree/ea9bdb69d61afd8c30526b4e7e51156f142ac255)
- 本机 Linux x86_64、Python 3.11.18、PyTorch 2.6.0+cpu、TorchVision 0.21.0+cpu、Ultralytics 8.4.174。8 个逻辑 CPU，约 15 GiB RAM，开始时约 69 GiB 可用磁盘。nvidia-smi 无法与驱动通信，实验固定 CPU FP32、4 线程、640×640、batch 1。
- 官方 YOLO11n 权重下载通过 SHA256 校验，值为 0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1。模型 80 类，按类别名解析 person，实际 ID 为 0。 [官方权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) · [官方模型说明](https://docs.ultralytics.com/models/yolo11/)
- KITTI 官方原始标注 ZIP SHA256 为 4efc76220d867e1c31bb980bbf8cbc02599f02a9cb4350effa98dbb04aaed880。标签整包下载初次超时，续传后通过 ZIP CRC 校验。12.6 GB 图片档案通过 HTTP 206 分段读取，提取开发和优化样本共 120 张，图片提取用时约 6 分钟。原始 KITTI 标签保留忽略区。 [官方数据入口](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2dobject)
- PyTorch 官方 CPU 轮子整包下载较慢，改由同一官方 CDN 分段下载并核对发布方 SHA256 后完成安装。依赖一致性检查通过。torch.cuda.is_available() 为 false。

## 数据和真实基线

每组 60 张，均包含 46 张无行人图、8 张单行人图和 6 张多行人图。开发、优化和团队测试清单互斥。阶段一仅下载开发和优化集图片。序列信息未纳入当前分割，邻近场景可能跨组。

| 集合 | 有效行人 | TP | FP | FN | 忽略预测 | Precision | Recall | F1 | FP/image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 开发 60 张 | 24 | 11 | 16 | 13 | 1 | 0.4074 | 0.4583 | 0.4314 | 0.2667 |
| 优化 60 张 | 31 | 12 | 17 | 19 | 3 | 0.4138 | 0.3871 | 0.4000 | 0.2833 |

B0 使用标准 predict 置信度 0.25、NMS IoU 0.70。优化集的 Recall 下限为 0.3770967742。26 项单元测试全部通过。

## 缓存等价性

每个集合取 9 张真实图像，分层覆盖无行人、单人和多人。检查 B0 和搜索矩形四个角点。两个集合共 90 次逐图对照，框数、框序、TP/FP/FN 与聚合指标相同，逐坐标容差 0.001 像素，置信度绝对容差 0.000001。实测 60 张图生成缓存约 8 秒，额外对照约数秒。回执分别在 results/cache_dev.json 和 results/cache_optimization.json。按阶段一采样检查通过后，Grid、Random、消融均使用优化集验证缓存。

## 实际执行入口

    python -m pip check
    python -B -m pytest -q -p no:cacheprovider
    python -B -m roadopt.cli check
    python -B -m roadopt.cli prepare-data
    python -B -m roadopt.cli smoke --official
    python -B -m roadopt.cli cache --split dev
    python -B -m roadopt.cli cache --split optimization
    python -B -m roadopt.cli baseline

开发集叠框保存在 results/dev/overlays。代码也支持使用完整官方 ZIP 的本地路径，方便在代理或分段下载不可用时复现。
