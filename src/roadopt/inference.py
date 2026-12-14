"""固定版本的 Ultralytics 推理和 NMS 前 person 候选捕获。"""
from dataclasses import dataclass
from importlib.metadata import version
import os
import time

import numpy as np
from tqdm import tqdm

from roadopt.download import fetch
from roadopt.io import project_path, sha256
from roadopt.metrics import Detection


@dataclass(frozen=True)
class Frame:
    candidates: np.ndarray
    in_shape: tuple[int, int]
    out_shape: tuple[int, int]


def weight_path(config):
    path = project_path(config, "weights")
    if not path.is_file():
        fetch(config["weights_url"], path)
    digest = sha256(path)
    if digest != config["weights_sha256"]:
        raise ValueError(f"Weight SHA256 mismatch for {path}: {digest}")
    return path


def configure_runtime(config):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config["_root"] / ".ultralytics"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")


def setup(config):
    configure_runtime(config)
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG
    import torch
    import torchvision  # use the same official NMS backend in capture and replay

    installed = version("ultralytics")
    if installed != config["ultralytics_version"]:
        raise RuntimeError(f"Install pinned Ultralytics {config['ultralytics_version']}; got {installed}")
    defaults = {"confidence": DEFAULT_CFG.conf if DEFAULT_CFG.conf is not None else 0.25,
                "nms_iou": DEFAULT_CFG.iou}
    if defaults != config["baseline"]:
        raise RuntimeError(f"Predict defaults {defaults} differ from config; inspect before changing B0")
    torch.set_num_threads(config["threads"])
    model = YOLO(str(weight_path(config)), task="detect")
    names = model.names
    target = next((key for key, name in names.items() if name == "person"), None)
    if target is None:
        raise ValueError("Public checkpoint does not expose a person class")
    return model, target, names, torch


def metadata(config, data_hash, split):
    path = weight_path(config)
    return {
        "split": split, "data_sha256": data_hash, "weights_sha256": sha256(path),
        "weights_url": config["weights_url"],
        "ultralytics": version("ultralytics"), "torch": version("torch"),
        "torchvision": version("torchvision"), "device": config["device"], "dtype": "float32",
        "threads": config["threads"], "imgsz": config["imgsz"], "batch": config["batch"],
        "rect": config["rect"], "max_det": config["max_det"],
        "target": "person", "nms": "single-label class-aware, keep winning person scores",
        "candidate_floor": min(config["search"]["confidence"][0], config["baseline"]["confidence"]),
    }


def predict_args(config, target, c, t):
    return dict(conf=c, iou=t, classes=[target], device=config["device"],
                imgsz=config["imgsz"], batch=config["batch"], rect=config["rect"],
                max_det=config["max_det"], agnostic_nms=False, quantize=32, augment=False,
                verbose=False, save=False, stream=True)


class OfficialPredictor:
    def __init__(self, config):
        self.config = config
        self.model, self.target, self.names, self.torch = setup(config)

    def predict(self, samples, confidence, nms_iou):
        args = predict_args(self.config, self.target, confidence, nms_iou)
        # Use one image per call. The YOLO list loader can otherwise form a single large batch.
        for sample in samples:
            result, = self.model.predict(source=str(sample.image), **args)
            yield [Detection(tuple(map(float, row[:4])), float(row[4]))
                   for row in result.boxes.data.cpu().numpy()]


def capture(config, samples):
    start = time.perf_counter()
    model, target, names, torch = setup(config)
    from ultralytics.models.yolo.detect import DetectionPredictor

    floor = min(config["search"]["confidence"][0], config["baseline"]["confidence"])

    class CapturePredictor(DetectionPredictor):
        def postprocess(self, preds, img, orig_imgs, **kwargs):
            raw = preds[0] if isinstance(preds, (tuple, list)) else preds
            if raw.ndim != 3 or raw.shape[1] != 4 + len(names):
                raise ValueError(f"Unexpected raw YOLO11 detection tensor shape: {tuple(raw.shape)}")
            if not isinstance(orig_imgs, list):
                raise TypeError("Expected original image arrays from the single-image loader")
            self.frames = []
            for output, original in zip(raw, orig_imgs, strict=True):
                boxes = output[:4].T
                scores = output[4:].T
                # 官方默认只为每个候选取最高分的类，然后应用目标类别过滤。
                best_score, best_class = scores.max(dim=1)
                mask = (best_class == target) & (best_score > floor)
                rows = torch.cat((boxes[mask], best_score[mask, None]), dim=1)
                self.frames.append(Frame(rows.float().cpu().numpy(), tuple(img.shape[-2:]),
                                         tuple(original.shape[:2])))
            return super().postprocess(preds, img, orig_imgs, **kwargs)

    frames = []
    args = predict_args(config, target, floor, config["baseline"]["nms_iou"])
    for sample in tqdm(samples, desc="YOLO11n raw candidates", unit="image"):
        for _ in model.predict(source=str(sample.image), predictor=CapturePredictor, **args):
            frames.extend(model.predictor.frames)
    if len(frames) != len(samples):
        raise RuntimeError("Raw frame count differs from image count")
    return frames, time.perf_counter() - start
