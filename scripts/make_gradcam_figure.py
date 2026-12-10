#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""make_gradcam_figure.py —— 生成论文图纸「图 7 Grad-CAM 关注区域可视化」

任务书「图纸内容及张数」第 7 张即为此图。做法：
    取演示目录中的若干样本（1 张真人 + 3 张不同材料的伪造），
    用两级级联模型做判定，再对**判定类**做 Grad-CAM，
    按 行=样本、列=原图/热力图/叠加图 拼成一张横向对比图。

用法:
    python scripts/make_gradcam_figure.py
    python scripts/make_gradcam_figure.py --samples data/demo/Live_真人活体.jpg ...

输出:
    docs/figures/图7-GradCAM关注区域.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fplib import CascadePredictor  # noqa: E402
from fplib.gradcam import jet_colormap  # noqa: E402

DEFAULT_SAMPLES = [
    "Live_真人活体.jpg",
    "Gelatin_明胶.jpg",
    "Latex_乳胶.jpg",
    "BodyDouble_高仿翻模.jpg",
]


def _setup_font() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"):
        try:
            plt.rcParams["font.sans-serif"] = [f]
            plt.rcParams["axes.unicode_minus"] = False
            fig = plt.figure(figsize=(1, 1))
            fig.text(0.5, 0.5, "中文测试")
            plt.close(fig)
            return
        except Exception:                                   # noqa: BLE001
            continue


def _gray_rgb(img: Image.Image, size: int) -> np.ndarray:
    return np.asarray(img.convert("L").resize((size, size), Image.BILINEAR).convert("RGB"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="*", default=None,
                    help="样本路径；默认取 data/demo 下的 4 张")
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures" / "图7-GradCAM关注区域.png"))
    ap.add_argument("--size", type=int, default=260)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    l1 = ROOT / "runs" / "two_stage_L1" / "efficientnet_b0" / "best.pt"
    l2 = ROOT / "runs" / "two_stage_L2" / "efficientnet_b0" / "best.pt"
    if not (l1.exists() and l2.exists()):
        print(f"缺少权重：{l1} / {l2}")
        return 1

    pred = CascadePredictor(l1, l2, device=args.device)

    if args.samples:
        paths = [Path(s) for s in args.samples]
    else:
        demo = ROOT / "data" / "demo"
        paths = [demo / n for n in DEFAULT_SAMPLES if (demo / n).exists()]
        if not paths:                       # 退回：取演示目录前 4 张
            paths = sorted(demo.glob("*.jpg"))[:4]
    if not paths:
        print("没有可用样本")
        return 1

    _setup_font()
    import matplotlib.pyplot as plt

    rows = []
    for p in paths:
        img = Image.open(p)
        res = pred.predict(img)
        thr = None
        with torch.enable_grad():
            if res["is_live"]:
                cam_pack = pred.l1.gradcam(img, pred.real_idx, size=args.size)
                title = f"{p.stem.split('_')[0]} → 判定：真人活体"
            else:
                cam_pack = pred.l2.gradcam(img, None, size=args.size)
                title = f"{p.stem.split('_')[0]} → 判定：{res['pred_zh']}（{res['conf']*100:.1f}%）"
        rows.append((p, img, cam_pack, title))
        print(f"  {p.name:<28} {title}")

    n = len(rows)
    fig, axes = plt.subplots(n, 3, figsize=(9.6, 3.1 * n), dpi=170)
    if n == 1:
        axes = np.array([axes])

    for i, (p, img, pack, title) in enumerate(rows):
        base = _gray_rgb(img, args.size)
        # 由 data URI 还原叠加图，避免重复计算
        import base64
        import io as _io
        ov = Image.open(_io.BytesIO(base64.b64decode(pack["overlay"].split(",")[1])))
        heat = Image.open(_io.BytesIO(base64.b64decode(pack["heat"].split(",")[1])))

        axes[i, 0].imshow(base)
        axes[i, 0].set_ylabel(title, fontsize=9.5, labelpad=8)
        axes[i, 1].imshow(np.asarray(heat))
        axes[i, 2].imshow(np.asarray(ov))
        axes[i, 0].set_title("模型输入（灰度）" if i == 0 else "", fontsize=10)
        axes[i, 1].set_title("Grad-CAM 热力图" if i == 0 else "", fontsize=10)
        axes[i, 2].set_title("叠加到原图" if i == 0 else "", fontsize=10)
        for j in range(3):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            for s in axes[i, j].spines.values():
                s.set_color("#8894a8")
                s.set_linewidth(0.6)

    fig.suptitle("图 7  Grad-CAM 关注区域可视化（暖色＝判定贡献最大的区域）",
                 fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.982))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n已保存 {out}  ({out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
