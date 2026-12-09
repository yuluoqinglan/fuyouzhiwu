#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
hf_download_ranges.py — 单个大文件的**分块并行**下载器（HTTP Range + 断点续传）

为什么需要
----------
现有的 hf_download_subset.py 是"按文件并行"：仓库里有多个文件时很快，
但**只有一个大文件时只会用 1 个连接**（实测 hf-mirror 单连接仅 0.07 MB/s，
856 MB 要 200 小时）。

本脚本把一个文件切成 N 块并发下载，每块独立续传，最后合并。

用法:
    python hf_download_ranges.py \
        --repo ThanhQuy78/socofing --file socofing.zip \
        --out "D:\\数据集文件\\指纹\\raw" \
        --chunks 8 --chunk-mb 32 --host hf-mirror.com
"""
import argparse
import json
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

LOCK = threading.Lock()
DONE = [0]


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}TB"


def head_size(url):
    req = urllib.request.Request(url, method="HEAD",
                                headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        cl = r.headers.get("Content-Length")
        return int(cl) if cl else 0


def fetch_chunk(url, start, end, part: Path, timeout=120, tries=6):
    """下载 [start, end] 区间到 part 文件（含续传）。"""
    want = end - start + 1
    for attempt in range(1, tries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have >= want:
            with LOCK:
                DONE[0] += have
            return True
        a = start + have
        headers = {"User-Agent": "Mozilla/5.0", "Range": f"bytes={a}-{end}"}
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                mode = "ab" if have else "wb"
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        with LOCK:
                            DONE[0] += len(chunk)
            if part.stat().st_size >= want:
                return True
        except Exception as e:
            if attempt >= tries:
                print(f"  [块 {start}-{end}] 失败: {str(e)[:70]}", flush=True)
                return False
            time.sleep(min(2 * attempt, 12))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=32)
    ap.add_argument("--host", default="hf-mirror.com")
    ap.add_argument("--keep-parts", action="store_true")
    args = ap.parse_args()

    import urllib.parse
    url = (f"https://{args.host}/datasets/{args.repo}/resolve/main/"
           f"{urllib.parse.quote(args.file)}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    final = out / Path(args.file).name

    print(f"URL : {url}")
    print(f"输出: {final}")
    size = head_size(url)
    if not size:
        print("[错误] 无法获取文件大小")
        return 2
    print(f"大小: {human(size)}")

    if final.exists() and final.stat().st_size == size:
        print("已存在且大小一致，跳过")
        return 0

    chunk = args.chunk_mb * 1024 * 1024
    ranges = []
    s = 0
    while s < size:
        e = min(s + chunk - 1, size - 1)
        ranges.append((s, e))
        s = e + 1
    print(f"分块: {len(ranges)} 块 × {args.chunk_mb} MB，并发 {args.chunks}\n")

    parts_dir = out / (final.name + ".parts")
    parts_dir.mkdir(exist_ok=True)
    part_files = [parts_dir / f"{i:05d}.part" for i in range(len(ranges))]

    DONE[0] = 0
    stop = threading.Event()

    def progress():
        t0 = time.time()
        while not stop.is_set():
            with LOCK:
                d = DONE[0]
            el = max(1e-6, time.time() - t0)
            spd = d / el
            pct = d / size * 100
            print(f"  进度 {human(d)}/{human(size)} ({pct:5.1f}%)  "
                  f"速度 {human(spd)}/s  剩余约 "
                  f"{(size-d)/max(1,spd)/60:.0f} 分钟", flush=True)
            stop.wait(20)

    th = threading.Thread(target=progress, daemon=True)
    th.start()

    from concurrent.futures import ThreadPoolExecutor, as_completed
    ok_all = True
    with ThreadPoolExecutor(max_workers=args.chunks) as ex:
        futs = {ex.submit(fetch_chunk, url, a, b, pf): (a, b)
                for (a, b), pf in zip(ranges, part_files)}
        for fu in as_completed(futs):
            if not fu.result():
                ok_all = False
    stop.set()

    if not ok_all:
        print("\n[失败] 有分块未完成，可重跑本命令续传（已下的块会保留）")
        return 1

    # 合并
    print("\n合并分块 ...")
    with open(final, "wb") as fo:
        for pf in part_files:
            with open(pf, "rb") as fi:
                shutil.copyfileobj(fi, fo, 1 << 20)
    got = final.stat().st_size
    print(f"  合并完成: {human(got)}")
    if got != size:
        print(f"[错误] 大小不符: {got} != {size}")
        return 1
    if not args.keep_parts:
        shutil.rmtree(parts_dir, ignore_errors=True)
    print(f"\n完成: {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
