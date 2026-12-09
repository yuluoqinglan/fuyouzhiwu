#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
build_two_stage.py — 从 8 类数据集派生出「两级分类」数据集

两级结构
--------
第一级（活体检测）：Real（真人） vs Fake（任何伪造）
第二级（材料识别）：对 Fake 再分 7 种材料

关键点
------
· 沿用 8 类数据集**完全相同的 train/val/test 划分**（该划分已按受试者防泄漏），
  因此两级实验与扁平 8 类实验**可直接对比**
· 用硬链接，不额外占磁盘

用法:
    python build_two_stage.py \
        --src "D:\\数据集文件\\指纹\\livdet13_cls" \
        --out1 "D:\\数据集文件\\指纹\\livdet13_stage1" \
        --out2 "D:\\数据集文件\\指纹\\livdet13_stage2"
"""
import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

SPLITS = ("train", "val", "test")
LIVE_DIR = "Live_真人活体"
CN2 = {
    "Gelatin_明胶": "Gelatin_明胶", "Latex_乳胶": "Latex_乳胶",
    "WoodGlue_木胶": "WoodGlue_木胶", "Playdoh_橡皮泥": "Playdoh_橡皮泥",
    "EcoFlex_硅橡胶": "EcoFlex_硅橡胶", "BodyDouble_高仿翻模": "BodyDouble_高仿翻模",
    "Modasil_改性硅胶": "Modasil_改性硅胶", "Silicone_硅胶": "Silicone_硅胶",
}


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out1", required=True, help="第一级 Real/Fake")
    ap.add_argument("--out2", required=True, help="第二级 7 种材料")
    args = ap.parse_args()

    src, out1, out2 = Path(args.src), Path(args.out1), Path(args.out2)
    if not src.is_dir():
        print(f"[错误] 源目录不存在: {src}")
        return 2

    c1 = {sp: Counter() for sp in SPLITS}
    c2 = {sp: Counter() for sp in SPLITS}

    for sp in SPLITS:
        d = src / sp
        if not d.is_dir():
            continue
        for cls_dir in sorted(x for x in d.iterdir() if x.is_dir()):
            name = cls_dir.name
            is_live = (name == LIVE_DIR) or name.startswith("Live")
            for f in cls_dir.iterdir():
                if not f.is_file():
                    continue
                lvl1 = "1_Real" if is_live else "2_Fake"
                link(f, out1 / sp / lvl1 / f.name)
                c1[sp][lvl1] += 1
                if not is_live:
                    dst2 = CN2.get(name, name)
                    link(f, out2 / sp / dst2 / f.name)
                    c2[sp][dst2] += 1

    print("=" * 66)
    print("第一级（活体检测：真人 vs 伪造）")
    print("=" * 66)
    print(f"{'split':<8}{'Real(真人)':>14}{'Fake(伪造)':>14}{'合计':>10}")
    print("-" * 48)
    t1 = Counter()
    for sp in SPLITS:
        r, k = c1[sp]["1_Real"], c1[sp]["2_Fake"]
        print(f"{sp:<8}{r:>14}{k:>14}{r+k:>10}")
        t1["Real"] += r
        t1["Fake"] += k
    print("-" * 48)
    print(f"{'合计':<8}{t1['Real']:>14}{t1['Fake']:>14}{sum(t1.values()):>10}")
    print(f"  不均衡比 Real:Fake = {t1['Real']/max(1,t1['Fake']):.2f} : 1")

    print()
    print("=" * 66)
    print("第二级（伪造材料识别，仅 Fake 样本）")
    print("=" * 66)
    classes2 = sorted({k for sp in SPLITS for k in c2[sp]})
    hdr = f"{'split':<8}" + "".join(f"{c.split('_')[0][:8]:>10}" for c in classes2) + f"{'合计':>9}"
    print(hdr)
    print("-" * len(hdr))
    t2 = Counter()
    for sp in SPLITS:
        row = [c2[sp][c] for c in classes2]
        print(f"{sp:<8}" + "".join(f"{v:>10}" for v in row) + f"{sum(row):>9}")
        for c in classes2:
            t2[c] += c2[sp][c]
    print("-" * len(hdr))
    print(f"{'合计':<8}" + "".join(f"{t2[c]:>10}" for c in classes2) + f"{sum(t2.values()):>9}")

    info1 = {
        "task": "第一级 活体检测（Real vs Fake）",
        "classes": ["1_Real", "2_Fake"],
        "counts_by_split_class": {sp: dict(c1[sp]) for sp in SPLITS},
        "total": dict(t1),
        "split_note": "与 livdet13_cls 完全一致的按受试者划分",
        "image_mode": "grayscale -> JPEG (硬链接)",
    }
    out1.mkdir(parents=True, exist_ok=True)
    (out1 / "dataset_info.json").write_text(
        json.dumps(info1, ensure_ascii=False, indent=2), encoding="utf-8")

    info2 = {
        "task": "第二级 伪造材料识别（仅 Fake）",
        "classes": classes2,
        "counts_by_split_class": {sp: dict(c2[sp]) for sp in SPLITS},
        "counts_by_class": dict(t2),
        "total": sum(t2.values()),
        "split_note": "与 livdet13_cls 一致；仅含伪造样本",
        "image_mode": "grayscale -> JPEG (硬链接)",
    }
    out2.mkdir(parents=True, exist_ok=True)
    (out2 / "dataset_info.json").write_text(
        json.dumps(info2, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n第一级: {out1}")
    print(f"第二级: {out2}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
