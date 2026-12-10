#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""make_roadmap_figure.py —— 生成论文图纸「图 1 技术路线图」

三层结构（数据层 → 方法层 → 系统层），内容与项目实际执行一致：
  · 数据层：LivDet 2011/2013/2015 → 预处理 → 按受试者重划 + MD5 泄漏审计
  · 方法层：扁平 8 类基线（三骨干对比）与两级级联（L1 活体 / L2 材料），
          统一评估口径（Top-1 / P / R / F1 / FAR / FRR / LOSO / Grad-CAM）
  · 系统层：Flask Web 系统（上传 → 预处理 → 两级推理 → Grad-CAM → 记录/导出）

用法:
    python scripts/make_roadmap_figure.py
输出:
    docs/figures/图1-技术路线图.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

INK = "#1d3356"
MUTED = "#5b6b83"

# 三个层次的主色（与作品集页一致：蓝 / 绿 / 金）
C_DATA = "#2f6fb5"
C_METHOD = "#2e9e6b"
C_SYS = "#c08a2e"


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


def box(ax, x, y, w, h, title, lines, color, *, title_size=11.5,
        line_size=9.2, fill="#ffffff") -> None:
    """画一个圆角卡片；title 为粗体标题，lines 为正文行。"""
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.32,rounding_size=1.1",
        linewidth=1.3, edgecolor=color, facecolor=fill, zorder=2,
    ))
    ax.add_patch(FancyBboxPatch(     # 顶部色条
        (x + 0.45, y + h - 0.72), w - 0.9, 0.40,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        linewidth=0, facecolor=color, alpha=0.9, zorder=3,
    ))
    ax.text(x + w / 2, y + h - 2.05, title, ha="center", va="top",
            fontsize=title_size, fontweight="bold", color=INK, zorder=4)
    ty = y + h - 4.15
    for ln in lines:
        ax.text(x + 1.1, ty, ln, ha="left", va="top",
                fontsize=line_size, color=MUTED, zorder=4, linespacing=1.4)
        ty -= 2.15


def arrow(ax, x1, y1, x2, y2, color=INK, lw=1.7) -> None:
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=14,
        linewidth=lw, color=color, shrinkA=1, shrinkB=1, zorder=1,
    ))


def band(ax, y, h, label, color) -> None:
    ax.add_patch(FancyBboxPatch(
        (1.2, y), 3.5, h,
        boxstyle="round,pad=0.08,rounding_size=0.9",
        linewidth=0, facecolor=color, alpha=0.10, zorder=0,
    ))
    ax.text(2.95, y + h / 2, label, ha="center", va="center",
            rotation=90, fontsize=12, fontweight="bold", color=color, zorder=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures" / "图1-技术路线图.png"))
    args = ap.parse_args()

    _setup_font()
    fig, ax = plt.subplots(figsize=(12.6, 14.2), dpi=180)
    ax.set_xlim(0, 100)
    ax.set_ylim(4, 130)
    ax.axis("off")

    ax.text(50, 127.4, "图 1  技术路线图", ha="center", va="center",
            fontsize=17, fontweight="bold", color=INK)
    ax.text(50, 124.4, "LivDet 指纹活体检测：从数据构建、模型对比到可解释的 Web 系统",
            ha="center", va="center", fontsize=11, color=MUTED)

    # ================= 数据层 =================
    band(ax, 100.0, 30.0, "数 据 层", C_DATA)
    box(ax, 6.0, 113.0, 26.0, 10.0, "公开竞赛数据集",
        ["LivDet 2011 / 2013 / 2015", "4 类采集设备 · 7 种伪造材料"], C_DATA)
    box(ax, 37.0, 113.0, 26.0, 10.0, "预处理与规范化",
        ["灰度化 → 统一 224×224", "ImageNet 均值方差归一化"], C_DATA)
    box(ax, 68.0, 113.0, 26.0, 10.0, "数据集构建",
        ["8 类：真人 + 明胶/乳胶/木胶/", "硅橡胶/改性硅胶/橡皮泥/高仿"], C_DATA)

    box(ax, 6.0, 101.0, 42.0, 9.5, "按受试者重新划分（关键）",
        ["264 组 → train 11,503 / val 3,254 / test 2,085",
         "同一手指多次按压不跨集合出现"], C_DATA)
    box(ax, 52.0, 101.0, 42.0, 9.5, "泄漏审计与均衡性检查",
        ["MD5 跨 split 比对：0 重复",
         "类别最大 11:1 → 一律用宏平均指标"], C_DATA)

    # 三框 → 汇流线 → 两框
    for xc in (19.0, 50.0, 81.0):
        ax.plot([xc, xc], [113.0, 111.6], color=C_DATA, lw=1.7, zorder=1)
    ax.plot([19.0, 81.0], [111.6, 111.6], color=C_DATA, lw=1.7, zorder=1)
    arrow(ax, 26.0, 111.6, 26.0, 110.5, C_DATA)
    arrow(ax, 73.0, 111.6, 73.0, 110.5, C_DATA)

    # ================= 方法层 =================
    band(ax, 57.0, 39.0, "方 法 层", C_METHOD)

    box(ax, 6.0, 80.6, 40.0, 14.4, "方案 A · 扁平 8 类基线",
        ["MobileNetV3-Large / EfficientNet-B0 / ResNet18",
         "ImageNet 迁移 · AdamW · Cosine · AMP · 早停",
         "同划分同超参，仅换骨干 → 控制变量对比"], C_METHOD)

    box(ax, 50.0, 88.9, 44.0, 6.1, "方案 B · 两级级联（主方案）",
        ["L1 判真伪 → L2 只在伪造样本上判材料"], C_METHOD,
        title_size=10.8, line_size=9.0)
    box(ax, 50.0, 80.6, 20.6, 8.0, "第一级 L1 · 活体检测",
        ["EfficientNet-B0", "输出 p(真人)，阈值可调"], C_METHOD,
        title_size=9.8, line_size=8.4)
    box(ax, 73.4, 80.6, 20.6, 8.0, "第二级 L2 · 材料识别",
        ["EfficientNet-B0", "7 类材料 Top-3"], C_METHOD,
        title_size=9.8, line_size=8.4)
    arrow(ax, 70.6, 84.6, 73.4, 84.6, C_METHOD)

    box(ax, 6.0, 58.6, 88.0, 12.6, "统一评估口径",
        ["分类：Top-1 · 精确率 P · 召回率 R · F1（宏平均）· 混淆矩阵",
         "活体：认假率 FAR · 拒真率 FRR · 阈值扫描曲线（业界口径）",
         "泛化：留一传感器 LOSO 四折；可解释：Grad-CAM 关注区域"], C_METHOD)

    # 数据层 → 方法层
    arrow(ax, 26.0, 101.0, 26.0, 95.0, C_DATA)
    arrow(ax, 73.0, 101.0, 73.0, 95.0, C_DATA)
    # 方法层内部
    arrow(ax, 26.0, 80.6, 26.0, 71.2, C_METHOD)
    arrow(ax, 83.7, 80.6, 83.7, 71.2, C_METHOD)

    # ================= 系统层 =================
    band(ax, 10.0, 40.0, "系 统 层", C_SYS)

    steps = [
        ("图像上传", ["网页拖拽 / 点选", "批量最多 50 张"]),
        ("预处理", ["与训练完全一致", "从 checkpoint 读设置"]),
        ("两级推理", ["L1 判真伪 → L2 判材料", "单张约 12 ms（GPU）"]),
        ("结果可视化", ["结论 + 材料 Top-3", "两级 Grad-CAM 热力图"]),
        ("记录与导出", ["SQLite 留痕", "CSV 导出 / 历史筛选"]),
    ]
    w, gap, y0, h = 15.6, 3.0, 35.0, 13.0
    x = 6.0
    for i, (t, lines) in enumerate(steps):
        box(ax, x, y0, w, h, t, lines, C_SYS, title_size=10.4, line_size=8.6)
        if i < len(steps) - 1:
            arrow(ax, x + w, y0 + h / 2, x + w + gap, y0 + h / 2, C_SYS)
        x += w + gap

    box(ax, 6.0, 16.0, 88.0, 9.0, "阈值策略与工程约束",
        ["门禁场景宁可拒真不可认假 → 提高阈值（FAR 2.14%→0.93%，FRR 0.67%→2.02%）",
         "4 GB 显存：AMP + 梯度裁剪 + batch 自动降档；推理与热力图共用一把锁"], C_SYS)

    # 方法层 → 系统层
    arrow(ax, 50.0, 58.6, 50.0, 48.0, C_SYS)
    ax.text(51.2, 53.4, "模型权重 + 阈值", ha="left", va="center",
            fontsize=9, color=C_SYS)

    fig.savefig(args.out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    out = Path(args.out)
    print(f"已保存 {out}  ({out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
