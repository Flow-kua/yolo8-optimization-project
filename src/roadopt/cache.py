"""保存原始候选与等价性报告。"""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from roadopt.inference import Frame, metadata
from roadopt.io import load_json, project_path, save_json, sha256


def locations(config, split):
    root = project_path(config, "cache_dir")
    return root / f"{split}.npz", root / f"{split}.json"


def save_cache(config, split, signature, frames, elapsed, validation):
    path, receipt = locations(config, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            np.savez_compressed(file,
                                rows=np.concatenate([frame.candidates for frame in frames]),
                                offsets=np.cumsum([0, *(len(frame.candidates) for frame in frames)]),
                                input_shapes=np.array([frame.in_shape for frame in frames]),
                                original_shapes=np.array([frame.out_shape for frame in frames]))
            file.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    result = {
        "signature": signature, "schema": 1, "archive_sha256": sha256(path), "capture_seconds": elapsed,
        "frames": len(frames), "candidates": sum(len(frame.candidates) for frame in frames),
        "validation": validation,
    }
    save_json(receipt, result)
    return result


def load_cache(config, split, data_hash, frame_count):
    path, receipt = locations(config, split)
    if not receipt.is_file() or not path.is_file():
        return None
    info = load_json(receipt)
    if (info.get("schema") != 1 or info.get("archive_sha256") != sha256(path) or
            info.get("frames") != frame_count or not info.get("validation", {}).get("passed") or
            info.get("signature") != metadata(config, data_hash, split)):
        return None
    with np.load(path, allow_pickle=False) as archive:
        rows, offsets = archive["rows"], archive["offsets"]
        frames = [Frame(rows[start:end], tuple(inp), tuple(out)) for start, end, inp, out in zip(
            offsets[:-1], offsets[1:], archive["input_shapes"], archive["original_shapes"], strict=True)]
    if len(frames) != frame_count:
        raise ValueError(f"Cache length mismatch for {split}")
    return frames, info
