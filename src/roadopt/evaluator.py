"""推理后端和公共匹配、候选评价。"""
import numpy as np

from roadopt.cache import load_cache
from roadopt.dataset import load_split
from roadopt.inference import OfficialPredictor, configure_runtime
from roadopt.metrics import Counts, match_image, summarize
from roadopt.objective import evaluate_objective
from roadopt.postprocess import postprocess


def score_predictions(config, samples, predictions, keep_matches=False):
    total = Counts()
    matches = []
    for sample, detections in zip(samples, predictions, strict=True):
        counts, rows, missed = match_image(detections, sample.ground_truth, sample.ignored,
                                          config["matching_iou"], config["ignore_coverage"])
        total += counts
        if keep_matches:
            matches.append((sample, rows, missed))
    return summarize(total), matches


class Evaluator:
    def __init__(self, config, split, official=False):
        self.config = config
        configure_runtime(config)
        self.samples, self.data_hash = load_split(config, split)
        eligible = None if official else load_cache(config, split, self.data_hash, len(self.samples))
        self.frames, self.cache_info = eligible or (None, None)
        self.official = None
        if self.frames is not None:
            import torch

            torch.set_num_threads(config['threads'])

    @property
    def backend(self):
        return "verified_raw_cache" if self.frames is not None else "official_predict"

    def predict(self, confidence, nms_iou):
        floor = min(self.config["search"]["confidence"][0], self.config["baseline"]["confidence"])
        if self.frames is not None and confidence >= floor:
            return (postprocess(frame, confidence, nms_iou, self.config["max_det"]) for frame in self.frames)
        if self.official is None:
            self.official = OfficialPredictor(self.config)
        return self.official.predict(self.samples, confidence, nms_iou)

    def metrics(self, confidence, nms_iou, keep_matches=False):
        return score_predictions(self.config, self.samples, self.predict(confidence, nms_iou), keep_matches)

    def evaluate(self, confidence, nms_iou, recall_min):
        metrics, _ = self.metrics(confidence, nms_iou)
        return evaluate_objective(confidence, nms_iou, metrics, recall_min)


def verify_cache(config, samples, frames):
    # 固定取每个出现的密度组最多三张，覆盖空标注及拥挤图像。
    chosen = [index for density in range(3) for index in
              [i for i, image in enumerate(samples) if min(len(image.ground_truth), 2) == density][:3]]
    image_subset = [samples[i] for i in chosen]
    official = OfficialPredictor(config)
    c0 = config["baseline"]["confidence"]
    t0 = config["baseline"]["nms_iou"]
    c_lo, c_hi = config["search"]["confidence"]
    t_lo, t_hi = config["search"]["nms_iou"]
    pairs = [(c0, t0), (c_lo, t_lo), (c_lo, t_hi), (c_hi, t_lo), (c_hi, t_hi)]
    reports = []
    tolerance = 1e-3
    for c, t in pairs:
        reference = list(official.predict(image_subset, c, t))
        replay = [postprocess(frames[i], c, t, config["max_det"]) for i in chosen]
        differences = []
        for image, expected, actual in zip(image_subset, reference, replay, strict=True):
            expected_rows = np.asarray([(*box.box, box.confidence) for box in expected]).reshape(-1, 5)
            actual_rows = np.asarray([(*box.box, box.confidence) for box in actual]).reshape(-1, 5)
            if expected_rows.shape != actual_rows.shape:
                differences.append({"id": image.image_id, "official_count": len(expected), "raw_count": len(actual)})
            elif not np.allclose(expected_rows[:, :4], actual_rows[:, :4], atol=tolerance, rtol=0):
                differences.append({"id": image.image_id, "max_coordinate_delta": float(
                    np.abs(expected_rows[:, :4] - actual_rows[:, :4]).max())})
            elif not np.allclose(expected_rows[:, 4], actual_rows[:, 4], atol=1e-6, rtol=0):
                differences.append({"id": image.image_id, "score_difference": True})
        official_metrics, _ = score_predictions(config, image_subset, reference)
        cache_metrics, _ = score_predictions(config, image_subset, replay)
        reports.append({"confidence": c, "nms_iou": t, "differences": differences,
                        "metrics_equal": official_metrics == cache_metrics,
                        "official_metrics": official_metrics, "cache_metrics": cache_metrics})
    return {
        "passed": all(not row["differences"] and row["metrics_equal"] for row in reports),
        "images": [sample.image_id for sample in image_subset],
        "atol_pixels": tolerance, "atol_confidence": 1e-6, "checks": reports,
    }
