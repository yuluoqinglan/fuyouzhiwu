#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""make_training_curves.py —— 生成论文图纸「图 4 三种模型训练与验证曲线对比」

数据直接读取各模型目录下的 train_log.csv（列：epoch,train_loss,train_acc,
val_loss,val_top1,val_top5,lr,sec），不做任何平滑或人工修饰。

用法:
    python scripts/make_training_curves.py
    python scripts/make_training_curves.py --runs runs/fp8_3models --out docs/figures/图4-...png

输出:
    docs/figures/图4-三种模型训练与验证曲线对比.png
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# 固定顺序与配色，保证三种模型在所有图里颜色一致
MODELS = [
    ("mobilenet_v3_large", "MobileNetV3-Large", "#2f6fb5"),
    ("efficientnet_b0", "EfficientNet-B0", "#2e9e6b"),
    ("resnet18", "ResNet18", "#d1892f"),
]


def _setup_font() -> None:
    for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"):
        try:
            plt.rcParams["font.sans-serif"] = [f]
            plt.rcParams["axes.unicode_minus"] = False
            fig = plt.figure(figsize=(1, 1))
            fig.text(0.5, 0.5, "中文")
            plt.close(fig)
            return
        except Exception:                                   # noqa: BLE001
            continue


def read_log(path: Path) -> dict[str, list[float]]:
    cols: dict[str, list[float]] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                if k is None:
                    continue
                try:
                    cols.setdefault(k.strip(), []).append(float(v))
                except (TypeError, ValueError):
                    pass
    return cols


def _style(ax, title: str, xlabel: str, ylabel: str, ylim=None) -> None:
    ax.set_title(title, fontsize=11.5, pad=8)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.grid(True, ls="--", lw=0.6, color="#d5dae3", alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=9)
    if ylim:
        ax.set_ylim(*ylim)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "runs" / "fp8_3models"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures" / "图4-三种模型训练与验证曲线对比.png"))
    args = ap.parse_args()

    runs = Path(args.runs)
    _setup_font()

    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.5), dpi=170)
    panels = [
        (axes[0], "train_loss", "图4a  训练损失", "损失"),
        (axes[1], "train_acc", "图4b  训练准确率", "准确率"),
        (axes[2], "val_loss", "图4c  验证损失", "损失"),
        (axes[3], "val_top1", "图4d  验证 Top-1 准确率", "准确率"),
    ]

    plotted = 0
    for sub, label, color in MODELS:
        log = runs / sub / "train_log.csv"
        if not log.exists():
            print(f"  跳过（无日志）：{log}")
            continue
        cols = read_log(log)
        ep = cols.get("epoch", [])
        plotted += 1
        best = max(cols.get("val_top1", [0]))
        for ax, key, _t, _y in panels:
            ys = cols.get(key, [])
            if not ys:
                continue
            ax.plot(ep, ys, marker="o", ms=3.2, lw=1.6, color=color,
                    label=f"{label}（best {best*100:.2f}%）" if key == "val_top1" else label)
            if key == "val_top1":
                i = ys.index(best)
                ax.scatter([ep[i]], [best], s=46, facecolor="white",
                           edgecolor=color, zorder=5, linewidth=1.4)

    if plotted == 0:
        print("没有任何 train_log.csv，无法绘图")
        return 1

    for ax, key, title, ylab in panels:
        _style(ax, title, "epoch", ylab)
        if key.endswith("acc") or key == "val_top1":
            ax.set_ylim(0, 1.02)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.legend(fontsize=8.2, frameon=False, loc="upper right" if "loss" in key else "lower right")

    fig.suptitle("图 4  三种骨干在同一划分、同一超参下的训练与验证曲线（20 epoch，ImageNet 预训练）",
                 fontsize=13, y=1.005)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"已保存 {out}  ({out.stat().st_size // 1024} KB，{plotted} 个模型)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
