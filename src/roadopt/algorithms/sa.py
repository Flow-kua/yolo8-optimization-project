"""模拟退火，初始样本计入预算，公共 runner 独立保留历史最佳可行解。"""
import math

import numpy as np

from roadopt.objective import rank_key


def run_search(evaluate_fn, search_config, seed):
    rng = np.random.default_rng(seed)
    budget = search_config["budget"]
    lower, upper = np.array([search_config["confidence"], search_config["nms_iou"]]).T

    def evaluate(x):
        c, t = np.clip(lower + x * (upper - lower), lower, upper)
        return evaluate_fn(float(c), float(t))

    initial = rng.random((min(budget, 6), 2))
    current, point = min(((evaluate(x), x) for x in initial), key=lambda pair: rank_key(pair[0]))
    steps = budget - len(initial)
    for i in range(steps):
        fraction = i / max(1, steps - 1)
        temperature = .08 * (.002 / .08) ** fraction
        proposal = np.clip(point + rng.normal(0, .18 * (.03 / .18) ** fraction, 2), 0, 1)
        candidate = evaluate(proposal)
        delta = candidate.score - current.score
        if delta <= 0 or rng.random() < math.exp(-delta / temperature):
            point, current = proposal, candidate
