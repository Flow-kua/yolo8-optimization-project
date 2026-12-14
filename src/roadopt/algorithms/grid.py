"""等距二维网格，包含边界。"""
from itertools import product

import numpy as np


def run_search(evaluate_fn, search_config, seed):
    rows, columns = search_config["grid_shape"]
    if rows < 2 or columns < 2 or rows * columns != search_config["budget"]:
        raise ValueError("Grid shape must cover exactly the evaluation budget")
    confidence = np.linspace(*search_config["confidence"], rows)
    nms_iou = np.linspace(*search_config["nms_iou"], columns)
    for c, t in product(confidence, nms_iou):
        evaluate_fn(float(c), float(t))
