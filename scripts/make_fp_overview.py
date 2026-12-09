#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_fp_overview.py — 生成指纹数据集样张总览（自动读取类别，适配任意版本）

从 <root>/dataset_info.json 读取类别清单，每类取若干张真实样本拼成总览图。
"""
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"D:\数据集文件\指纹\livdet13_cls")
OUT = Path(r"D:\数据集文件\指纹\_指纹_八类样张总览.png")

DESC = {
    "Live": "真实手指按压采集，脊线连续、汗孔清晰",
    "Gelatin": "明胶翻模，质地偏软、脊线边缘略糊",
    "Latex": "乳胶翻模，对比度偏低、易出现气泡",
    "WoodGlue": "木胶成膜翻模，常出现干裂与不规则纹理",
    "Silicone": "硅胶翻模，脊线锐利但偏硬、反光不同",
    "Playdoh": "橡皮泥压印，纹理粗糙、细节保留差",
    "EcoFlex": "硅橡胶翻模，弹性高、脊线浅且偏软",
    "BodyDouble": "高仿翻模（Body Double），最接近真指，最难区分",
    "Modasil": "改性硅胶翻模，表面细腻、近似真实",
}


def load_font(size):
    for n in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "arial.ttf"):
        p = Path("C:/Windows/Fonts") / n
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                continue
    return ImageFont.load_default()


def main():
    info = json.loads((ROOT / "dataset_info.json").read_text(encoding="utf-8"))
    classes = info["classes"]
    cn = info.get("class_cn", {})
    print(f"类别 {len(classes)}: {classes}")

    rnd = random.Random(17)
    tile = 260
    pad = 10
    label_h = 66
    cols = 4

    f_title = load_font(18)
    f_small = load_font(13)
    f_head = load_font(25)

    rows = []
    for c in classes:
        d = ROOT / "train" / f"{c}_{cn.get(c, c)}"
        files = sorted(d.glob("*.jpg")) if d.is_dir() else []
        n_tr = len(files)
        n_te = len(list((ROOT / "test" / f"{c}_{cn.get(c, c)}").glob("*.jpg")))
        pick = rnd.sample(files, min(cols, len(files))) if files else []
        rows.append((c, cn.get(c, c), n_tr, n_te, pick))

    W = cols * (tile + pad) + pad
    H = 80 + len(rows) * (tile + label_h + pad) + pad
    sheet = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(sheet)

    total = info.get("total")
    dr.text((pad, 12), f"LivDet2013 指纹数据集 · {len(classes)} 类样张总览",
            fill="black", font=f_head)
    dr.text((pad, 48),
            f"来源：LivDet 2013（指纹活体检测竞赛）｜4 种采集设备 · 灰度图｜"
            f"共 {total:,} 张，按受试者划分（train {info['counts_by_split']['train']:,} / "
            f"test {info['counts_by_split']['test']:,}）",
            fill=(95, 95, 95), font=f_small)

    y = 86
    for c, ccn, n_tr, n_te, pick in rows:
        dr.rectangle([pad, y, W - pad, y + 5], fill=(80, 60, 135))
        dr.text((pad + 2, y + 9), f"{ccn}（{c}）", fill=(15, 15, 15), font=f_title)
        stat = f"训练 {n_tr} / 测试 {n_te}"
        tw = dr.textlength(stat, font=f_small)
        dr.text((W - pad - tw - 4, y + 14), stat, fill=(110, 110, 110), font=f_small)
        dr.text((pad + 2, y + 38), DESC.get(c, ""), fill=(70, 70, 90), font=f_small)

        x = pad
        iy = y + label_h
        for fp in pick:
            try:
                with Image.open(fp) as im:
                    im = im.convert("L").convert("RGB").resize(
                        (tile, tile), Image.LANCZOS)
                sheet.paste(im, (x, iy))
                dr.rectangle([x, iy, x + tile - 1, iy + tile - 1],
                             outline=(190, 190, 200), width=1)
            except Exception:
                pass
            x += tile + pad
        y = iy + tile + pad

    sheet.save(OUT)
    print(f"已生成: {OUT}  尺寸 {sheet.size}")
    print()
    print(f"{'英文':<12}{'中文':<10}{'训练':>7}{'测试':>7}  {'占比':>7}")
    print("-" * 58)
    for c, ccn, n_tr, n_te, _ in rows:
        n = n_tr + n_te
        print(f"{c:<12}{ccn:<10}{n_tr:>7}{n_te:>7}  {n/max(1,total)*100:>6.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
