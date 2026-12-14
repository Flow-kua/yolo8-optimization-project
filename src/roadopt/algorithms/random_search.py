"""随机基准与成对置信度消融。"""
from random import Random


def run_search(evaluate_fn, search_config, seed):
    confidence = Random(seed)
    nms_iou = Random(seed ^ 0x7A69E23B)
    for _ in range(search_config["budget"]):
        c = confidence.uniform(*search_config["confidence"])
        t = nms_iou.uniform(*search_config["nms_iou"])
        evaluate_fn(c, search_config.get("fixed_nms_iou", t))
