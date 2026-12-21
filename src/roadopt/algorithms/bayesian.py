from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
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

    target = search_config["recall_min"]
    # 先预测，再选一组参数进行实际评价
    while len(rows) < budget:
        candidates = rng.random((1024, 2))
        def predict(key):
            gp = GaussianProcessRegressor(kernel=Matern(.22, nu=2.5),
                optimizer=None, normalize_y=True, alpha=1e-6)
            gp.fit(np.asarray(points), [getattr(row, key) for row in rows])
            mu, sd = gp.predict(candidates, return_std=True)
            return mu, np.maximum(sd, 1e-10)
        rec, sr = predict("recall")
        prob = ndtr((rec-target)/sr)
        feasible = [row.fp_per_image for row in rows if row.feasible]
        # 还没有可行解时，先看召回率达标的概率
        score = prob
        if feasible:
            mu, sd = predict("fp_per_image")
            # 误检越少越好，所以用当前最小值减去预测值
            delta = min(feasible)-mu
            z = delta/sd
            ei = delta*ndtr(z)+sd*np.exp(-z*z/2)/np.sqrt(2*np.pi)
            score = np.maximum(ei, 0)*prob
        if score.max() <= 1e-14:
            score = sr
        record(candidates[score.argmax()])
