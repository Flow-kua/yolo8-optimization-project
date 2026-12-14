"""公开 KITTI 原始图片和二维标注。"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import random
import re

from roadopt.io import load_json, project_path, save_json, sha256


LABEL_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip"
IMAGE_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip"
SPLITS = ("dev", "optimization", "test")
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Sample:
    image_id: str
    image: Path
    ground_truth: tuple[Box, ...]
    ignored: tuple[Box, ...]


def read_kitti(lines):
    valid, ignored = [], []
    for number, line in enumerate(lines, 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 15:
            raise ValueError(f"KITTI label line {number}: expected at least 15 fields")
        if parts[0] not in {"Pedestrian", "Person_sitting", "DontCare"}:
            continue
        box = tuple(float(value) for value in parts[4:8])
        if not (box[0] < box[2] and box[1] < box[3]):
            raise ValueError(f"KITTI label line {number}: invalid box {box}")
        if parts[0] == "Pedestrian":
            valid.append(box)
        else:
            ignored.append(box)
    return tuple(valid), tuple(ignored)


def stratum(count):
    return min(count, 2)


def make_splits(counts, sizes, seed):
    """按每张图的行人数分层，无序列 ID 时以图像为单位抽样。"""
    if set(sizes) != set(SPLITS) or any(sizes[name] < 1 for name in SPLITS):
        raise ValueError("Exactly three positive split sizes are required")
    if sum(sizes.values()) > len(counts):
        raise ValueError("Requested split sizes exceed the labeled corpus")
    rng = random.Random(seed)
    groups = [[key for key in sorted(counts) if stratum(counts[key]) == i] for i in range(3)]
    proportions = [len(group) / len(counts) for group in groups]
    for group in groups:
        rng.shuffle(group)
    out = {}
    for name in SPLITS:
        size = sizes[name]
        quotas = [0, 0, 0]
        for _ in range(size):
            available = [i for i, group in enumerate(groups) if len(group) > quotas[i]]
            picked = max(available, key=lambda i: size * proportions[i] - quotas[i])
            quotas[picked] += 1
        selected = []
        for i, count in enumerate(quotas):
            selected.extend(groups[i][:count])
            del groups[i][:count]
        out[name] = sorted(selected)
    return out


def write_splits(config, counts, label_hash):
    split_ids = make_splits(counts, config["split_sizes"], config["split_seed"])
    for name, ids in split_ids.items():
        save_json(project_path(config, "splits_dir") / f"{name}.json", {
            "dataset": config["dataset"], "split": name, "seed": config["split_seed"],
            "labels_url": LABEL_URL, "images_url": IMAGE_URL, "labels_archive_sha256": label_hash,
            "images": [{"id": image_id, "pedestrians": counts[image_id]} for image_id in ids],
        })
    return split_ids


def read_manifests(config):
    seen = set()
    documents = {}
    for name in SPLITS:
        path = project_path(config, "splits_dir") / f"{name}.json"
        doc = load_json(path)
        ids = [row["id"] for row in doc["images"]]
        if (doc["split"] != name or doc["dataset"] != config["dataset"] or
                doc["seed"] != config["split_seed"] or len(ids) != config["split_sizes"][name] or
                len(set(ids)) != len(ids) or seen.intersection(ids) or
                any(not re.fullmatch(r"[0-9]{6}", key) for key in ids)):
            raise ValueError(f"Invalid or overlapping manifest: {path}")
        seen.update(ids)
        documents[name] = doc
    if {doc["labels_archive_sha256"] for doc in documents.values()} != {config["labels_sha256"]}:
        raise ValueError("Manifest label revision differs from the configured official archive")
    return documents


def load_split(config, name):
    manifest = read_manifests(config)[name]
    root = project_path(config, "data_dir")
    samples = []
    digest = hashlib.sha256()
    digest.update(bytes.fromhex(sha256(project_path(config, "splits_dir") / f"{name}.json")))
    for row in manifest["images"]:
        key = row["id"]
        image = root / "training" / "image_2" / f"{key}.png"
        label = root / "training" / "label_2" / f"{key}.txt"
        if not image.is_file() or not label.is_file():
            raise FileNotFoundError(f"Missing {image} or {label}; run prepare-data --fetch {name}")
        truth, ignored = read_kitti(label.read_text().splitlines())
        if len(truth) != row["pedestrians"]:
            raise ValueError(f"{key}: label count differs from manifest")
        for path in (image, label):
            digest.update(bytes.fromhex(sha256(path)))
        samples.append(Sample(key, image, truth, ignored))
    return samples, digest.hexdigest()


def verify_data(config, splits):
    expected = config.get("pilot_data_sha256", {})
    verified = {}
    for split in splits:
        samples, digest = load_split(config, split)
        same_as_pilot = digest == expected[split] if split in expected else None
        if same_as_pilot is False:
            raise ValueError(f"{split}: data hash {digest} differs from the reference pilot {expected[split]}")
        verified[split] = {
            "images": len(samples), "pedestrians": sum(len(sample.ground_truth) for sample in samples),
            "data_sha256": digest, "matches_pilot": same_as_pilot,
        }
    return verified
