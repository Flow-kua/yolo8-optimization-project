from roadopt.objective import rank_key
import numpy as np


def run_search(evaluate_fn, search_config, seed):
    # 先随机选 6 组参数
    rng = np.random.default_rng(seed)
    budget = search_config["budget"]
    lo, hi = np.array([search_config["confidence"], search_config["nms_iou"]]).T
    points, rows = [], []

    def record(x):
        c, t = np.clip(lo + x*(hi-lo), lo, hi)
        # 这里用的是小组统一的评价函数
        value = evaluate_fn(float(c), float(t))
        points.append(x)
        rows.append(value)

    for x in rng.random((min(6, budget), 2)):
        record(x)
    if budget <= 6:
        return

    def rank(i):
        return rank_key(rows[i])

    pop = list(range(6))
    # 随机挑两个，留下较好的一个
    def select():
        return points[min(rng.choice(pop, 2, replace=False), key=rank)]
    while len(rows) < budget:
        start = len(rows)
        for _ in range(min(6, budget-len(rows))):
            a, b = select(), select()
            # 交叉和变异
            w = rng.random(2) if rng.random() < .8 else np.ones(2)
            child = w*a + (1-w)*b
            child += (rng.random(2) < .2)*rng.normal(0, .12, 2)
            child = np.clip(child, 0, 1)
            if np.any(np.all(np.asarray(points) == child, axis=1)):
                child = rng.random(2)
            record(child)
        # 从父代和子代中保留最好的 6 个
        pop = sorted(pop + list(range(start, len(rows))), key=rank)[:6]
