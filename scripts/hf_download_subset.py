#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
hf_download_subset.py — 按子目录前缀下载 HF 数据集（断点续传 + 并行 + 大小校验）

只下载指定前缀下的文件，避免把用不到的配置（如 detection）一起拉下来。

用法:
    python hf_download_subset.py --repo bloombio/phytoplankton-microscopy \
        --out "D:\\数据集文件\\浮游植物\\raw" --prefix classification/ \
        --concurrency 3 --host hf-mirror.com

特性:
  · 每个文件独立断点续传（HTTP Range），中断后可重跑
  · 完成后校验字节数与 API 报告的大小一致
  · 主域名失败自动回退备用域名
  · 实时进度（已下/总大小、速度、剩余时间）
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

LOCK = threading.Lock()
STATE = {"done": 0, "total": 0, "bytes": 0, "t0": time.time()}


def api_tree(host, repo):
    url = f"https://{host}/api/datasets/{repo}/tree/main?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def list_files(hosts, repo, prefix, rounds=6):
    """列目录；网络抖动时多轮重试（实测 hf-mirror 偶发瞬时不可达）。"""
    last = None
    for r in range(rounds):
        for h in hosts:
            try:
                rows = api_tree(h, repo)
                files = [x for x in rows
                         if x.get("type") == "file" and x["path"].startswith(prefix)]
                return h, files
            except Exception as e:
                last = e
                print(f"  [警告] 第{r+1}轮 {h} 列目录失败: "
                      f"{str(e)[:80]}", flush=True)
        if r < rounds - 1:
            time.sleep(min(3 * (r + 1), 15))
    raise RuntimeError(f"所有域名都失败: {last}")


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def download_one(hosts, repo, relpath, dest: Path, expect_size):
    """下载单个文件，支持断点续传。返回 (relpath, ok, msg)。"""
    part = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)

    # 已完整下载过
    if dest.exists() and expect_size and dest.stat().st_size == expect_size:
        with LOCK:
            STATE["done"] += 1
            STATE["bytes"] += expect_size
        return relpath, True, "已存在，跳过"

    tries = 0
    while tries < 6:
        tries += 1
        h = hosts[(tries - 1) % len(hosts)]
        url = f"https://{h}/datasets/{repo}/resolve/main/{relpath}"
        have = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "Mozilla/5.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                code = r.getcode()
                if code == 200 and have:
                    # 服务器不支持 Range，从头下
                    have = 0
                    part.unlink(missing_ok=True)
                total_len = r.headers.get("Content-Length")
                total_len = int(total_len) if total_len else None
                mode = "ab" if have else "wb"
                got = have
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(1 << 20)   # 1MB
                        if not chunk:
                            break
                        f.write(chunk)
                        got += len(chunk)
                        with LOCK:
                            STATE["bytes"] += len(chunk)
            # 校验
            final = part.stat().st_size
            if expect_size and final != expect_size:
                raise IOError(f"大小不符: 得到 {final}, 期望 {expect_size}")
            part.replace(dest)
            with LOCK:
                STATE["done"] += 1
            return relpath, True, f"OK {human(final)}"
        except Exception as e:
            with LOCK:
                pass
            if tries >= 6:
                return relpath, False, f"失败({tries}次): {e}"
            time.sleep(min(2 * tries, 10))
    return relpath, False, "未知失败"


def progress_loop(stop_evt):
    while not stop_evt.is_set():
        with LOCK:
            done, total, b = STATE["done"], STATE["total"], STATE["bytes"]
        el = time.time() - STATE["t0"]
        spd = b / el if el > 0 else 0
        print(f"  进度 {done}/{total} 个文件 | 已下载 {human(b)} | "
              f"速度 {human(spd)}/s", flush=True)
        stop_evt.wait(15)


def reorder_round_robin(files):
    """把文件按组（train_part0..N / validation / test）轮流交错排序。

    该数据集的分片是**按类别排序**的：若按 API 返回顺序下载，会先下完整个
    test 再下 train，导致中途无法构建类别齐全的数据集。交错后，任意进度下
    各 split / 各 part 都有覆盖。
    """
    import collections
    groups = collections.OrderedDict()
    for f in files:
        name = f["path"].split("/")[-1]
        key = name.split("-")[0]          # train_part0 / validation / test
        groups.setdefault(key, []).append(f)
    ordered = []
    queues = list(groups.values())
    while any(queues):
        for q in queues:
            if q:
                ordered.append(q.pop(0))
    return ordered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--host", default="hf-mirror.com")
    ap.add_argument("--shard-index", type=int, default=0,
                    help="多进程并行时本进程负责的分片序号（0 起）")
    ap.add_argument("--shard-total", type=int, default=1,
                    help="多进程并行时的分片总数（各进程负责不重叠的文件子集）")
    args = ap.parse_args()

    if args.shard_total > 1 and not (0 <= args.shard_index < args.shard_total):
        print(f"[错误] shard-index 必须在 [0, {args.shard_total}) 内")
        return 2

    hosts = [args.host]
    alt = "huggingface.co" if args.host != "huggingface.co" else "hf-mirror.com"
    hosts.append(alt)

    out = Path(args.out)
    print(f"仓库   : {args.repo}")
    print(f"输出   : {out}")
    print(f"前缀   : {args.prefix or '(全部)'}")
    print(f"域名   : {hosts}")
    if args.shard_total > 1:
        print(f"分片   : {args.shard_index + 1}/{args.shard_total} "
              f"（本进程只负责 1/{args.shard_total} 的文件）")
    print()

    host, files = list_files(hosts, args.repo, args.prefix)
    print(f"列目录成功（{host}），命中 {len(files)} 个文件")
    total_size = sum(f.get("size", 0) or 0 for f in files)
    print(f"总大小: {human(total_size)}\n")

    # 交错排序：保证任意进度下各 split / 各 part 都有覆盖（分片是按类别排序的）
    files = reorder_round_robin(files)
    print(f"下载顺序：按 (train_part0..N / validation / test) 轮流交错\n")

    # 多进程并行：按取模切分，各进程文件集合**互不重叠**，
    # 避免两个进程同时写同一个 .part 导致数据损坏。
    if args.shard_total > 1:
        total_before = len(files)
        files = [f for i, f in enumerate(files)
                 if i % args.shard_total == args.shard_index]
        shard_size = sum(f.get("size", 0) or 0 for f in files)
        print(f"分片 {args.shard_index}/{args.shard_total}: "
              f"本进程负责 {len(files)}/{total_before} 个文件，"
              f"{human(shard_size)}\n")

    STATE["total"] = len(files)
    stop_evt = threading.Event()
    th = threading.Thread(target=progress_loop, args=(stop_evt,), daemon=True)
    th.start()

    results = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {}
        for f in files:
            rel = f["path"]
            dest = out / rel
            futs[ex.submit(download_one, hosts, args.repo, rel, dest, f.get("size"))] = rel
        for fu in as_completed(futs):
            rel, ok, msg = fu.result()
            results.append((rel, ok, msg))
            print(f"  [{'OK' if ok else 'FAIL'}] {rel.split('/')[-1]:<42} {msg}", flush=True)

    stop_evt.set()
    ok_n = sum(1 for _, ok, _ in results if ok)
    print(f"\n完成: {ok_n}/{len(results)} 个文件")
    bad = [r for r in results if not r[1]]
    if bad:
        print("失败清单:")
        for rel, _, msg in bad:
            print(f"  {rel}: {msg}")
        return 1

    meta = {
        "repo": args.repo, "prefix": args.prefix, "host": host,
        "files": [{"path": f["path"], "size": f.get("size")} for f in files],
        "total_size": total_size,
    }
    (out / "_download_manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"清单: {out / '_download_manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
