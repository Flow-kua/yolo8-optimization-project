"""在 letterbox 坐标进行官方 NMS，再还原到原图坐标。"""
from roadopt.metrics import Detection


def restore_boxes(boxes, input_shape, original_shape):
    from ultralytics.utils.ops import scale_boxes

    return scale_boxes(input_shape, boxes, original_shape)


def postprocess(frame, confidence, nms_iou, max_det):
    import torch
    import torchvision  # ensure official prediction and replay choose the same NMS backend
    from ultralytics.utils.nms import non_max_suppression

    # 原始坐标为 xywh；官方 NMS 先转 xyxy，再按要求进行抑制和截断。
    raw = torch.from_numpy(frame.candidates.T.copy()).unsqueeze(0)
    # Ultralytics reserves a last dimension of 6 for end-to-end outputs.
    if raw.shape[-1] == 6:
        raw = torch.cat((raw, raw.new_zeros((1, 5, 1))), dim=-1)
    selected, = non_max_suppression(raw, confidence, nms_iou, nc=1, max_det=max_det)
    selected[:, :4] = restore_boxes(selected[:, :4], frame.in_shape, frame.out_shape)
    return [Detection(tuple(map(float, row[:4])), float(row[4])) for row in selected.tolist()]
