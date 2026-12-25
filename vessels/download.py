"""Retrieve the original archive in resumable HTTP ranges."""

import hashlib
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

URL = "https://ndownloader.figshare.com/files/34969398"
SIZE = 1764974308
MD5 = "789c80dd5376a82063e27fa49192bac9"


def verify(path):
    with path.open("rb") as f:
        digest = hashlib.md5()
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != MD5:
        raise ValueError(f"Incorrect FIVES checksum: {path}")


def download(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "fives-34969398.rar"
    if target.exists():
        verify(target)
        return target
    step = 8 * 2**20

    def fetch(start):
        end = min(start + step, SIZE) - 1
        part = folder / f"{start}.part"
        if part.exists() and part.stat().st_size == end - start + 1:
            return part
        for attempt in range(5):
            try:
                with requests.get(
                    URL,
                    headers={"Range": f"bytes={start}-{end}"},
                    stream=True,
                    timeout=90,
                ) as r:
                    r.raise_for_status()
                    if r.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                        raise OSError("Expected byte range from Figshare")
                    with part.open("wb") as out:
                        for chunk in r.iter_content(2**18):
                            out.write(chunk)
                    if part.stat().st_size != end - start + 1:
                        raise OSError("Incomplete range")
                    return part
            except (OSError, requests.RequestException):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(5) as pool:
        parts = list(pool.map(fetch, range(0, SIZE, step)))
    temp = target.with_suffix(".tmp")
    with temp.open("wb") as out:
        for part in parts:
            with part.open("rb") as f:
                shutil.copyfileobj(f, out)
    verify(temp)
    temp.replace(target)
    for part in parts:
        part.unlink()
    return target


def extract(archive, folder):
    verify(Path(archive))
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    if shutil.which("unrar"):
        cmd = ["unrar", "x", "-o+", "-idq", str(archive), str(folder) + "/"]
    else:
        cmd = [shutil.which("bsdtar") or "tar", "-xf", str(archive), "-C", str(folder)]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    extract(download("data"), "data")
