"""统一的逐图匹配与跨图微平均。"""
from dataclasses import dataclass, fields
from enum import StrEnum

from roadopt.dataset import Box


class Outcome(StrEnum):
    TP = "tp"
    FP = "fp"
    IGNORED = "ignored"


@dataclass(frozen=True)
class Detection:
    box: Box
    confidence: float


@dataclass(frozen=True)
class Match:
    detection: Detection
    outcome: Outcome
    truth_index: int | None = None


@dataclass(frozen=True)
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    ignored: int = 0
    images: int = 0

    def __add__(self, other):
        return Counts(*(getattr(self, field.name) + getattr(other, field.name) for field in fields(self)))


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def iou(a, b):
    shared = intersection(a, b)
    return divide(shared, area(a) + area(b) - shared)


def match_image(predictions, truth, ignores=(), matching_iou=0.5, ignore_coverage=0.5):
    remaining = set(range(len(truth)))
    matches = []
    for detection in sorted(predictions, key=lambda pred: -pred.confidence):
        box = detection.box
        best = max(remaining, key=lambda idx: (iou(box, truth[idx]), -idx), default=None)
        if best is not None and iou(box, truth[best]) >= matching_iou:
            remaining.remove(best)
            matches.append(Match(detection, Outcome.TP, best))
        elif any(divide(intersection(box, ignored), area(box)) >= ignore_coverage for ignored in ignores):
            matches.append(Match(detection, Outcome.IGNORED))
        else:
            matches.append(Match(detection, Outcome.FP))
    counts = Counts(sum(m.outcome == Outcome.TP for m in matches),
                    sum(m.outcome == Outcome.FP for m in matches), len(remaining),
                    sum(m.outcome == Outcome.IGNORED for m in matches), 1)
    return counts, matches, tuple(sorted(remaining))


def summarize(counts):
    precision = divide(counts.tp, counts.tp + counts.fp)
    recall = divide(counts.tp, counts.tp + counts.fn)
    return {
        **{field.name: getattr(counts, field.name) for field in fields(counts)},
        "ground_truth": counts.tp + counts.fn,
        "precision": precision, "recall": recall,
        "f1": divide(2 * precision * recall, precision + recall),
        "fp_per_image": divide(counts.fp, counts.images),
        "fn_per_image": divide(counts.fn, counts.images),
    }
