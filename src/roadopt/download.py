"""从官方 ZIP 按需提取真实 KITTI 图片，支持用已下载档案重跑。"""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import io
from pathlib import Path
import re
from shutil import copyfileobj
from threading import local
import time
from urllib.request import urlopen
from zipfile import ZipFile

from tqdm import tqdm
import requests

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
        self.worker = local()
        self.url = url
        self.block = lru_cache(maxsize=8)(self._block)
        _, self.size = self._range("bytes=-1")
        self.position = 0

    def _range(self, interval):
        # 让中间缓存区分 Range，避免从缓存收到其他区间的旧响应。
        suffix = "&" if "?" in self.url else "?"
        if not hasattr(self.worker, "session"):
            self.worker.session = requests.Session()
        for attempt in range(5):
            try:
                with self.worker.session.get(f"{self.url}{suffix}roadopt={interval[6:]}",
                        headers={"Range": interval, "Accept-Encoding": "identity"},
                        stream=True, timeout=(15, 60)) as response:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if response.status_code != 206 or not match:
                        raise OSError(f"HTTP {response.status_code}: expected partial content for {interval}")
                    start, end, size = map(int, match.groups())
                    if interval == "bytes=-1":
                        expected = (size - 1, size - 1)
                    else:
                        expected = tuple(map(int, interval[6:].split("-")))
                    if (start, end) != expected:
                        raise OSError(f"Range mismatch: {expected} versus {(start, end)}")
                    data = response.content
                    if len(data) != end - start + 1:
                        raise OSError("Truncated ZIP range")
                    return data, size
            except OSError:
                if attempt == 4:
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
        window = getattr(self.worker, "window", None)
        if window:
            start, data = window
            if start <= self.position <= end <= start + len(data):
                result = data[self.position-start:end-start]
                self.position = end
                return result
        output = bytearray()
        while self.position < end:
            index, offset = divmod(self.position, self.block_size)
            part = self.block(index)[offset:offset + end - self.position]
            output.extend(part)
            self.position += len(part)
        return bytes(output)

    def close(self):
        if hasattr(self.worker, "session"):
            self.worker.session.close()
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
                if not label.exists():
                    label.write_bytes(blob)
                elif label.read_bytes() != blob:
                    raise ValueError(f"Local label differs from archive: {label}")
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
    local_images = config["_root"] / "data/kitti/training/image_2"
    for path in paths:
        cached = local_images / path.name
        if not path.exists() and cached.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(cached.read_bytes())
    paths = [path for path in paths if not path.is_file()]
    if paths:
        source = Path(image_zip).open("rb") if image_zip else RemoteArchive(IMAGE_URL)
        with source, ZipFile(source) as archive, tqdm(total=len(paths), desc="KITTI", unit="image", mininterval=5) as progress:
            def extract(path):
                info = archive.getinfo(path.relative_to(root).as_posix())
                if isinstance(source, RemoteArchive):
                    # 在 ZipFile 的读锁外并发取整张图；由 ZipFile 解析本地头并验证 CRC。
                    start = info.header_offset
                    end = min(source.size-1, start + info.compress_size + 1024)
                    data, length = source._range(f"bytes={start}-{end}")
                    if length != source.size:
                        raise OSError("Archive length changed")
                    source.worker.window = start, data
                blob = archive.read(info)
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_suffix(".partial")
                partial.write_bytes(blob)
                partial.replace(path)
                progress.update()

            with ThreadPoolExecutor(max_workers=20) as pool:
                for _ in pool.map(extract, paths):
                    pass
    return {name: len(values) for name, values in ids.items()}
