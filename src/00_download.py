"""Resumable, segmented HTTPS downloader for NCBI Pathogen Detection files.

NCBI throttles individual connections, so large files are fetched as N byte
ranges in parallel; each part resumes from where it stopped, with 3 retries
and exponential backoff. Parts are concatenated and size-checked at the end.

Usage: python src/00_download.py URL OUT_PATH [--parts 16] [--workers 8]
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

CHUNK = 1 << 16
# identity: otherwise small files arrive gzip-encoded, Content-Length is the
# compressed size and byte ranges would not line up with the decoded stream.
HEADERS = {"User-Agent": "amr-ecoli-ml-downloader/1.0", "Accept-Encoding": "identity"}


def remote_size(url: str) -> int:
    r = requests.head(url, headers=HEADERS, timeout=60, allow_redirects=True)
    r.raise_for_status()
    if r.headers.get("Accept-Ranges", "bytes") != "bytes":
        raise RuntimeError("server does not support byte ranges")
    return int(r.headers["Content-Length"])


def fetch_part(url: str, part: Path, start: int, end: int, progress: dict) -> None:
    """Fetch one byte range; gives up after 3 consecutive attempts with no progress."""
    want = end - start + 1
    attempt, prev = 0, -1
    while attempt < 3:
        have = part.stat().st_size if part.exists() else 0
        if have >= want:
            progress[part.name] = want
            return
        attempt = 1 if have > prev else attempt + 1  # reset when bytes arrived
        prev = have
        try:
            h = dict(HEADERS, Range=f"bytes={start + have}-{end}")
            with requests.get(url, headers=h, stream=True, timeout=120) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"expected 206, got {r.status_code}")
                with open(part, "ab") as f:
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
                        progress[part.name] = f.tell()
        except Exception as e:  # noqa: BLE001
            wait = 10 * 2 ** (attempt - 1)
            print(f"  {part.name}: attempt {attempt} failed ({e}); retry in {wait}s",
                  flush=True)
            time.sleep(wait)
    have = part.stat().st_size if part.exists() else 0
    if have < want:
        raise RuntimeError(f"{part.name}: incomplete after 3 attempts ({have}/{want})")


def download(url: str, out: Path, n_parts: int, workers: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    size = remote_size(url)
    if out.exists() and out.stat().st_size == size:
        print(f"{out.name}: already complete ({size:,} bytes)")
        return
    step = -(-size // n_parts)
    ranges = [(i * step, min(size, (i + 1) * step) - 1) for i in range(n_parts)
              if i * step < size]
    parts = [out.with_name(f"{out.name}.part{i:02d}") for i in range(len(ranges))]
    progress = {p.name: (p.stat().st_size if p.exists() else 0) for p in parts}
    print(f"{out.name}: {size / 1e6:.1f} MB in {len(parts)} parts", flush=True)

    t0, last = time.time(), 0.0
    with ThreadPoolExecutor(min(workers, len(parts))) as pool:
        futs = [pool.submit(fetch_part, url, p, s, e, progress)
                for p, (s, e) in zip(parts, ranges)]
        while not all(f.done() for f in futs):
            time.sleep(1)
            if time.time() - last >= 30:
                done = sum(progress.values())
                rate = done / max(time.time() - t0, 1) / 1e3
                print(f"  {done / 1e6:7.1f}/{size / 1e6:.1f} MB "
                      f"({100 * done / size:5.1f}%) ~{rate:.0f} KB/s", flush=True)
                last = time.time()
        for f in futs:
            f.result()

    with open(out, "wb") as w:
        for p in parts:
            w.write(p.read_bytes())
    if out.stat().st_size != size:
        raise RuntimeError(f"size mismatch: {out.stat().st_size} != {size}")
    for p in parts:
        p.unlink()
    print(f"{out.name}: complete ({size:,} bytes, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out", type=Path)
    ap.add_argument("--parts", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8,
                    help="max concurrent connections (NCBI returns 503 above ~10)")
    a = ap.parse_args()
    try:
        download(a.url, a.out, a.parts, a.workers)
    except Exception as e:  # noqa: BLE001
        print(f"DOWNLOAD FAILED: {e}", file=sys.stderr)
        sys.exit(1)
