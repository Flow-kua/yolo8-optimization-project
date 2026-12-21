"""在归一化阈值空间进行同步粒子群搜索。"""
import numpy as np

from roadopt.objective import rank_key


def run_search(evaluate_fn, search_config, seed):
    rng = np.random.default_rng(seed)
    budget = search_config["budget"]
    lower, upper = np.array([search_config["confidence"], search_config["nms_iou"]]).T
    size = min(6, budget)
    position = rng.random((size, 2))
    velocity = rng.uniform(-.1, .1, position.shape)
    personal = position.copy()
    scores = [None] * size
    for offset in range(0, budget, size):
        if offset:
            leader = personal[min(range(size), key=lambda i: rank_key(scores[i]))].copy()
            local, social = rng.random((2, size, 2))
            velocity = (.7 * velocity + 1.5 * local * (personal - position)
                        + 1.5 * social * (leader - position))
            step = position + np.clip(velocity, -.20, .20)
            velocity = np.where((step < 0) | (step > 1), 0, np.clip(velocity, -.20, .20))
            position = np.clip(step, 0, 1)
        for i in range(min(size, budget - offset)):
            c, t = np.clip(lower + position[i] * (upper - lower), lower, upper)
            value = evaluate_fn(float(c), float(t))
            if scores[i] is None or rank_key(value) < rank_key(scores[i]):
                personal[i] = position[i]
                scores[i] = value
