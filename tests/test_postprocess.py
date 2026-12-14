import numpy as np
import pytest

from roadopt.inference import Frame
from roadopt.postprocess import postprocess, restore_boxes

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")


def test_restore_letterbox_and_clip_at_original_boundaries():
    boxes = torch.tensor([[20.0, 190.0, 200.0, 300.0], [-1.0, 150.0, 650.0, 490.0]])
    result = restore_boxes(boxes, (640, 640), (160, 320))
    assert result.tolist() == [[10, 15, 100, 70], [0, 0, 320, 160]]


def test_nms_overlap_boundary_and_confidence_boundary():
    frame = Frame(np.array([[10, 10, 10, 10, .875],
                            [7.5, 10, 5, 10, .75],
                            [40, 40, 10, 10, .5]], dtype=np.float32), (64, 64), (64, 64))
    assert len(postprocess(frame, .5, .49, 300)) == 1
    assert len(postprocess(frame, .5, .5, 300)) == 2
    assert len(postprocess(frame, .49, .5, 300)) == 3
    assert len(postprocess(frame, .49, .5, 1)) == 1


def test_empty_candidates():
    frame = Frame(np.empty((0, 5), dtype=np.float32), (64, 64), (64, 64))
    assert postprocess(frame, .25, .7, 300) == []


def test_six_raw_candidates_are_not_misread_as_end_to_end():
    candidates = np.array([[5 + 8 * i, 5, 4, 4, .75] for i in range(6)], dtype=np.float32)
    frame = Frame(candidates, (64, 64), (64, 64))
    assert len(postprocess(frame, .25, .7, 300)) == 6
