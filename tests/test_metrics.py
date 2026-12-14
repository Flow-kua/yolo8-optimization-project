import pytest

from roadopt.dataset import read_kitti
from roadopt.metrics import Counts, Detection, Outcome, iou, match_image, summarize


A = (0, 0, 10, 10)
B = (30, 10, 40, 20)
HALF = (0, 0, 5, 10)


@pytest.mark.parametrize(("boxes", "truth", "expected"), [
    ([A], [A], Counts(1, 0, 0, 0, 1)),
    ([B], [A], Counts(0, 1, 1, 0, 1)),
    ([A], [], Counts(0, 1, 0, 0, 1)),
    ([], [A], Counts(0, 0, 1, 0, 1)),
    ([], [], Counts(images=1)),
    ([A, A], [A], Counts(1, 1, 0, 0, 1)),
    ([B, A], [A, B], Counts(2, 0, 0, 0, 1)),
    ([HALF], [A], Counts(1, 0, 0, 0, 1)),
])
def test_matching(boxes, truth, expected):
    predictions = [Detection(box, 0.9 - i * 0.1) for i, box in enumerate(boxes)]
    counts, _, _ = match_image(predictions, truth)
    assert counts == expected


def test_score_order_and_best_available_gt():
    overlap = (4, 0, 14, 10)
    counts, rows, _ = match_image([Detection(A, 0.2), Detection(A, 0.95)], (A, overlap), matching_iou=0.4)
    assert counts.tp == 2
    assert [(row.detection.confidence, row.truth_index) for row in rows] == [(0.95, 0), (0.2, 1)]


def test_ignore_uses_prediction_coverage_and_gt_precedes_ignore():
    half = (30, 10, 35, 20)
    counts, rows, _ = match_image([Detection(A, 0.8), Detection(B, 0.7)], [A], [A, half])
    assert counts == Counts(1, 0, 0, 1, 1)
    assert [row.outcome for row in rows] == [Outcome.TP, Outcome.IGNORED]


def test_kitti_maps_class_names_and_original_pixel_coordinates():
    def label(name):
        return f"{name} 0 2 0 12.5 30 45.5 80 0 0 0 0 0 0 0"

    truth, ignore = read_kitti(map(label, ["Pedestrian", "Car", "Cyclist", "Person_sitting", "DontCare"]))
    assert truth == ((12.5, 30, 45.5, 80),)
    assert ignore == truth * 2


def test_micro_averaging_and_zero_denominator():
    metric = summarize(Counts(1, 0, 0, 0, 1) + Counts(2, 1, 3, 2, 1))
    assert metric["recall"] == 0.5
    assert metric["precision"] == 0.75
    assert metric["fp_per_image"] == 0.5
    assert metric["fn_per_image"] == 1.5
    assert metric["ground_truth"] == 6
    assert summarize(Counts())["recall"] == 0
    assert iou(A, HALF) == 0.5
