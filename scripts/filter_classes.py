#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
filter_classes.py — 从现有 ImageFolder 中筛选部分类别，硬链接生成新数据集

用途：livdet8（8 类）→ livdet5（4 个传感器共有的 5 类），
      保持原有 train/val/test 划分不变（该划分已按受试者做过防泄漏审计）。

用法:
    python filter_classes.py --src "D:\\...\\livdet8" --out "D:\\...\\livdet5" \
        --classes Live_真人活体 Gelatin_明胶 Latex_乳胶 Silicone_硅胶 WoodGlue_木胶
"""
import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

SPLITS = ("train", "val", "test")


def link_or_copy(src: Path, dst: Path):
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", nargs="+", required=True)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    keep = set(args.classes)

    print(f"源: {src}")
    print(f"保留 {len(keep)} 类: {sorted(keep)}")

    written = Counter()
    per = {}
    for sp in SPLITS:
        d = src / sp
        if not d.is_dir():
            continue
        per[sp] = Counter()
        for cls_dir in sorted(x for x in d.iterdir() if x.is_dir()):
            if cls_dir.name not in keep:
                continue
            dst_dir = out / sp / cls_dir.name
            dst_dir.mkdir(parents=True, exist_ok=True)
            for f in sorted(cls_dir.iterdir()):
                if not f.is_file():
                    continue
                link_or_copy(f, dst_dir / f.name)
                per[sp][cls_dir.name] += 1
                written[sp] += 1

    classes = sorted(keep)
    print()
    print(f"{'split':<8}" + "".join(f"{c.split('_')[0]:>12}" for c in classes)
          + f"{'合计':>9}")
    print("-" * (8 + 12 * len(classes) + 9))
    tot = Counter()
    for sp in SPLITS:
        if sp not in per:
            continue
        row = [per[sp][c] for c in classes]
        print(f"{sp:<8}" + "".join(f"{v:>12}" for v in row) + f"{sum(row):>9}")
        for c in classes:
            tot[c] += per[sp][c]
    print("-" * (8 + 12 * len(classes) + 9))
    print(f"{'合计':<8}" + "".join(f"{tot[c]:>12}" for c in classes)
          + f"{sum(tot.values()):>9}")

    info = {
        "source": str(src), "out": str(out),
        "classes": classes,
        "counts_by_split": {sp: written[sp] for sp in SPLITS if sp in per},
        "counts_by_split_class": {sp: dict(per[sp]) for sp in per},
        "total": sum(written.values()),
        "note": "由 livdet8 筛选得到；train/val/test 划分与原数据集完全一致（已按受试者防泄漏）",
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n清单: {out / 'dataset_info.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
