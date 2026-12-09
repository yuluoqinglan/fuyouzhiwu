#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
build_loso.py — 构建「留一传感器」跨设备泛化数据集

设计
----
1. 只保留 4 个传感器**共有**的 5 类：Live / Gelatin / Latex / Silicone / WoodGlue
2. test = 被留出的那个传感器的**全部**样本（训练时完全没见过该设备）
3. train/val = 其余 3 个传感器，按 (传感器,受试者) 分组，避免受试者泄漏

用途：检验模型是"真的在判断伪造手法"，还是"靠认设备纹理抄近路"。

用法:
    python build_loso.py --meta "D:\\...\\livdet8\\metadata.csv" \
        --src "D:\\...\\livdet8" \
        --out "D:\\数据集文件\\指纹\\loso_biometrika" \
        --holdout Biometrika
"""
import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

COMMON = ["Live", "Gelatin", "Latex", "Silicone", "WoodGlue"]
CN = {"Live": "真人活体", "Gelatin": "明胶", "Latex": "乳胶",
      "Silicone": "硅胶", "WoodGlue": "木胶"}


def link_or_copy(src: Path, dst: Path):
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--src", required=True, help="livdet8 根目录（含 train/val/test）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    meta = Path(args.meta)
    src = Path(args.src)
    out = Path(args.out)

    rows = list(csv.DictReader(open(meta, encoding="utf-8-sig")))
    rows = [r for r in rows if r["class"] in COMMON]
    hold = [r for r in rows if r["sensor"] == args.holdout]
    rest = [r for r in rows if r["sensor"] != args.holdout]
    print(f"留出传感器: {args.holdout}")
    print(f"  test 样本(该传感器全部): {len(hold)}")
    print(f"  其余传感器样本: {len(rest)}")

    # 按 (传感器,受试者) 分组，在 rest 内部切 val
    groups = sorted({(r["sensor"], r["subject"]) for r in rest})
    import random
    rnd = random.Random(args.seed)
    rnd.shuffle(groups)
    n_va = max(1, int(round(len(groups) * args.val_frac)))
    val_g = set(groups[:n_va])
    print(f"  其余传感器共 {len(groups)} 个(传感器,受试者)组，"
          f"取 {n_va} 组作 val")

    def find_file(r):
        """在 src/<split>/<cls_CN> 下找该文件名（metadata 里的 file 是 basename）"""
        for sp in ("train", "val", "test"):
            p = src / sp / f"{r['class']}_{CN[r['class']]}" / r["file"]
            if p.exists():
                return p
        return None

    written = defaultdict(Counter)
    miss = 0
    for r in rows:
        cls = r["class"]
        d = out / ("test" if r["sensor"] == args.holdout else
                   ("val" if (r["sensor"], r["subject"]) in val_g else "train"))
        d = d / f"{cls}_{CN[cls]}"
        d.mkdir(parents=True, exist_ok=True)
        f = find_file(r)
        if f is None:
            miss += 1
            continue
        link_or_copy(f, d / r["file"])
        written[d.parent.name][cls] += 1

    print(f"\n{'split':<8}" + "".join(f"{c:>10}" for c in COMMON) + f"{'合计':>9}")
    print("-" * 60)
    tot = Counter()
    for sp in ("train", "val", "test"):
        vals = [written[sp][c] for c in COMMON]
        print(f"{sp:<8}" + "".join(f"{v:>10}" for v in vals) + f"{sum(vals):>9}")
        for c in COMMON:
            tot[c] += written[sp][c]
    print("-" * 60)
    print(f"{'合计':<8}" + "".join(f"{tot[c]:>10}" for c in COMMON)
          + f"{sum(tot.values()):>9}")
    if miss:
        print(f"\n[警告] {miss} 个文件在源目录找不到")

    info = {
        "holdout_sensor": args.holdout,
        "classes": COMMON,
        "note": ("test 为留出传感器的全部样本（训练时完全未见过该设备）；"
                 "train/val 来自其余传感器，按(传感器,受试者)分组防泄漏"),
        "counts_by_split": {sp: dict(written[sp]) for sp in ("train", "val", "test")},
        "total": sum(tot.values()),
        "missing_files": miss,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n输出: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
