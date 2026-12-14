"""从官方 ZIP 按需提取真实 KITTI 图片，支持用已下载档案重跑。"""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import io
from pathlib import Path
import re
from shutil import copyfileobj
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

from tqdm import tqdm

from roadopt.dataset import IMAGE_URL, LABEL_URL, SPLITS, read_kitti, read_manifests, write_splits
from roadopt.io import project_path, sha256


def fetch(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    try:
        with urlopen(url, timeout=30) as response, partial.open("wb") as stream:
            copyfileobj(response, stream)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


class RemoteArchive(io.RawIOBase):
    """让 zipfile 通过 HTTP Range 读取 ZIP64 目录与选中的图片。"""
    block_size = 256 * 1024

    def __init__(self, url):
        super().__init__()
        self.url = url
        self.block = lru_cache(maxsize=8)(self._block)
        _, self.size = self._range("bytes=-1")
        self.position = 0

    def _range(self, interval):
        # 让中间缓存区分 Range，避免从缓存收到其他区间的旧响应。
        suffix = "&" if "?" in self.url else "?"
        request = Request(f"{self.url}{suffix}roadopt={interval[6:]}",
                          headers={"Range": interval, "Accept-Encoding": "identity"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=25) as response:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if response.status != 206 or not match:
                        raise OSError(f"Expected HTTP 206 with Content-Range for {interval}")
                    start, end, size = map(int, match.groups())
                    if interval == "bytes=-1":
                        expected = (size - 1, size - 1)
                    else:
                        expected = tuple(map(int, interval[6:].split("-")))
                    if (start, end) != expected:
                        raise OSError(f"Range mismatch: {expected} versus {(start, end)}")
                    data = response.read(end - start + 2)
                    if len(data) != end - start + 1:
                        raise OSError("Truncated ZIP range")
                    return data, size
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)

    def _block(self, index):
        start = index * self.block_size
        end = min(self.size, start + self.block_size) - 1
        data, size = self._range(f"bytes={start}-{end}")
        if size != self.size:
            raise OSError("Archive length changed")
        return data

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise OSError("Negative ZIP seek")
        self.position = base + offset
        return self.position

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.position + size)
        output = bytearray()
        while self.position < end:
            index, offset = divmod(self.position, self.block_size)
            part = self.block(index)[offset:offset + end - self.position]
            output.extend(part)
            self.position += len(part)
        return bytes(output)

    def close(self):
        self.block.cache_clear()
        super().close()


def prepare_data(config, wanted, label_zip=None, image_zip=None):
    root = project_path(config, "data_dir")
    splits_dir = project_path(config, "splits_dir")
    manifests = read_manifests(config) if any((splits_dir / f"{split}.json").exists() for split in SPLITS) else None
    labels = Path(label_zip) if label_zip else root.parent / "kitti-labels.zip"
    if not labels.is_file() and label_zip is None:
        fetch(LABEL_URL, labels)
    label_hash = sha256(labels)
    if label_hash != config['labels_sha256']:
        raise ValueError(f'KITTI label archive SHA256 mismatch: {label_hash}')
    counts = {}
    with ZipFile(labels) as archive:
        for name in archive.namelist():
            if re.fullmatch(r"training/label_2/\d{6}\.txt", name):
                blob = archive.read(name)
                label = root / name
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_bytes(blob)
                counts[label.stem] = len(read_kitti(blob.decode("ascii").splitlines())[0])
    if len(counts) != 7481:
        raise ValueError(f"Expected 7481 official KITTI train labels, got {len(counts)}")
    if manifests is None:
        ids = write_splits(config, counts, label_hash)
    else:
        ids = {}
        for split, manifest in manifests.items():
            rows = manifest["images"]
            if any(counts.get(row["id"]) != row["pedestrians"] for row in rows):
                raise ValueError(f"{split}: manifest does not match the official archive labels")
            ids[split] = [row["id"] for row in rows]
    selected = [key for name in wanted for key in ids[name]]
    paths = [root / "training" / "image_2" / f"{key}.png" for key in selected]
    paths = [path for path in paths if not path.is_file()]
    if paths:
        with tqdm(total=len(paths), desc="KITTI labeled images", unit="image") as progress:
            workers = 8
            with ThreadPoolExecutor(max_workers=workers) as pool:
                jobs = [pool.submit(extract_images, paths[i::workers], root, image_zip, progress)
                        for i in range(workers) if paths[i::workers]]
                for job in jobs:
                    job.result()
    return {name: len(values) for name, values in ids.items()}


def extract_images(paths, root, image_zip, progress):
    source = Path(image_zip).open("rb") if image_zip else RemoteArchive(IMAGE_URL)
    with source, ZipFile(source) as archive:
        for path in paths:
            blob = archive.read(path.relative_to(root).as_posix())
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".partial")
            partial.write_bytes(blob)
            partial.replace(path)
            progress.update()
