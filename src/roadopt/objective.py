"""公共目标、约束与排序。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Evaluation:
    confidence: float
    nms_iou: float
    tp: int
    fp: int
    fn: int
    ignored: int
    images: int
    ground_truth: int
    precision: float
    recall: float
    f1: float
    fp_per_image: float
    fn_per_image: float
    violation: float
    feasible: bool
    score: float


def evaluate_objective(confidence, nms_iou, metrics, recall_min):
    if not metrics["images"] or not metrics["ground_truth"]:
        raise ValueError("A scored split requires images and valid pedestrian ground truth")
    violation = max(0.0, recall_min - metrics["recall"])
    feasible = violation == 0.0
    # 标量供 SA 算接受概率，完全相同的能量用 rank_key 排序。
    score = metrics["fp"] / (metrics["fp"] + metrics["images"]) if feasible else 1 + violation
    return Evaluation(confidence, nms_iou, **metrics, violation=violation, feasible=feasible, score=score)


def rank_key(value):
    return (not value.feasible, value.violation, value.fp_per_image,
            -value.recall, value.confidence, value.nms_iou)
