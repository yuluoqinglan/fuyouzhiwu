#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
eval_models.py — 统一在 test 集评估多个已训练模型，生成对比表与图表

用法:
    python scripts/eval_models.py --runs runs/cls_agml7 --data "D:\\...\\AgML_7class_imagefolder"
    python scripts/eval_models.py --runs runs/cls_agml7 --data ... --size 64
"""
import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cls import (IMAGENET_MEAN, IMAGENET_STD, MODELS,  # noqa: E402
                       ShuffledLabel, build_model)


def load_trained(weights: Path, num_classes: int, device):
    """从 ckpt 载入已训练权重。"""
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    name = ck.get("model") or weights.parent.parent.name
    classes = ck.get("classes")
    m = build_model(name, num_classes, pretrained=False)
    sd = ck.get("state_dict", ck)
    m.load_state_dict(sd, strict=False)
    m.to(device).eval()
    return name, classes, m


@torch.no_grad()
def predict_all(model, loader, device, num_classes):
    import numpy as np
    y_true, y_pred = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)          # 注意：不可命名为 out，会遮蔽输出目录变量
        p = logits.argmax(1).cpu().tolist()
        y_pred.extend(p)
        y_true.extend(y.tolist())
    return np.array(y_true), np.array(y_pred)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="训练输出根目录（内含 <模型>/best.pt）")
    ap.add_argument("--data", required=True, help="ImageFolder 根目录（含 test/）")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default="", help="输出目录，默认同 --runs")
    ap.add_argument("--aug-mode", dest="aug_mode", default="default",
                    choices=["default", "finger", "plain"],
                                        help="必须与训练时一致：finger/plain 用 Resize((size,size)) 不裁剪")
    args = ap.parse_args()

    runs, data = Path(args.runs), Path(args.data)
    out = Path(args.out) if args.out else runs
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    print(f"设备: {device}")
    print(f"数据: {data}")
    print(f"输出: {out}\n")

    test_dir = data / "test"
    if not test_dir.is_dir():
        print(f"[错误] 缺少 test 目录: {test_dir}")
        return 2

    # 预处理必须与训练时的**验证**预处理完全一致，否则指标会严重偏低。
    #   default: Resize(size*1.14) + CenterCrop(size)
    #   finger : Resize((size,size)) 直接压成正方形（不裁剪，避免切掉指纹边缘的材料痕迹）
    if args.aug_mode in ("finger", "plain"):
        tf = transforms.Compose([
            transforms.Resize((args.size, args.size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        tf = transforms.Compose([
            transforms.Resize(int(args.size * 1.14)),
            transforms.CenterCrop(args.size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    ds = datasets.ImageFolder(str(test_dir), transform=tf)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=(device.type == "cuda"))
    classes = ds.classes
    K = len(classes)
    print(f"test 集: {len(ds):,} 张, {K} 类: {classes}\n")

    rows = []
    for sub in sorted([d for d in runs.iterdir() if d.is_dir()]):
        w = sub / "best.pt"
        if not w.exists():
            continue
        print("=" * 74)
        print(f"[{sub.name}]")
        try:
            import gc
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            name, ck_classes, model = load_trained(w, K, device)
            n_param = sum(p.numel() for p in model.parameters()) / 1e6
        except Exception:
            print(f"  加载失败：")
            traceback.print_exc()
            continue

        t0 = time.time()
        import numpy as np
        from sklearn.metrics import (accuracy_score, classification_report,
                                     confusion_matrix, precision_recall_fscore_support)
        y_true, y_pred = predict_all(model, dl, device, K)
        el = time.time() - t0

        acc = accuracy_score(y_true, y_pred)
        labels = list(range(K))
        p, r, f1, sup = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=None, zero_division=0)
        pm, rm, fm, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="macro", zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=labels)

        # top-5（K<5 时等于 K）
        k5 = min(5, K)
        top5 = None
        try:
            model.eval()
            correct5 = 0
            total = 0
            with torch.no_grad():
                for x, y in dl:
                    x = x.to(device)
                    logits = model(x)      # 同样不可用 out
                    _, pr = logits.topk(k5, 1, True, True)
                    correct5 += sum(int(y[i]) in pr[:, i].tolist() for i in range(y.size(0)))
                    total += y.size(0)
            top5 = correct5 / max(1, total)
        except Exception:
            pass

        print(f"  test Top-1 = {acc:.4f}   Top-{k5} = "
              f"{top5 if top5 is None else round(top5,4)}   "
              f"P/R/F1(macro) = {pm:.4f}/{rm:.4f}/{fm:.4f}   ({el:.0f}s)")
        for i, c in enumerate(classes):
            print(f"    {c:<14} P={p[i]:.4f} R={r[i]:.4f} F1={f1[i]:.4f} n={sup[i]}")

        row = {
            "model": sub.name, "test_top1": float(acc),
            "test_top5": float(top5) if top5 is not None else "",
            "precision_macro": float(pm), "recall_macro": float(rm),
            "f1_macro": float(fm), "params_M": round(n_param, 2),
            "n_test": int(len(y_true)),
            "per_class": {classes[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                       "f1": float(f1[i]), "support": int(sup[i])}
                          for i in range(K)},
            "confusion": cm.tolist(),
            "labels": classes,
        }
        (out / f"{sub.name}_test_metrics.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        rows.append(row)

    if not rows:
        print("\n没有可评估的模型")
        return 1

    # 合并训练耗时
    for r in rows:
        mp = runs / r["model"] / "train_meta.json"
        if mp.exists():
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                r["best_val_top1"] = m.get("best_val_top1")
                r["train_minutes"] = m.get("train_minutes")
                r["best_epoch"] = m.get("best_epoch")
            except Exception:
                pass

    rows.sort(key=lambda x: x["test_top1"], reverse=True)
    cols = ["model", "test_top1", "test_top5", "precision_macro", "recall_macro",
            "f1_macro", "params_M", "best_val_top1", "train_minutes", "best_epoch", "n_test"]
    cp = out / "test_comparison.csv"
    with open(cp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])

    print("\n" + "=" * 88)
    print("test 集模型对比（按 Top-1 降序）")
    print("=" * 88)
    print(f"{'#':<3}{'模型':<18}{'Top-1':>9}{'Top-5':>9}{'P':>8}{'R':>8}{'F1':>8}"
          f"{'参数量':>10}{'训练(min)':>11}")
    print("-" * 88)
    for i, r in enumerate(rows, 1):
        t5 = r["test_top5"]
        t5s = f"{t5:.4f}" if isinstance(t5, float) else "-"
        print(f"{i:<3}{r['model']:<18}{r['test_top1']:>9.4f}{t5s:>9}"
              f"{r['precision_macro']:>8.4f}{r['recall_macro']:>8.4f}"
              f"{r['f1_macro']:>8.4f}{r['params_M']:>9.2f}M"
              f"{(r.get('train_minutes') or 0):>11.1f}")
    print("=" * 88)
    print(f"CSV: {cp}")

    # ---- 画图 ----
    try:
        draw(rows, classes, out)
    except Exception:
        print("(绘图失败)")
        traceback.print_exc()
    return 0


def draw(rows, classes, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager

    want = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "SimSun"]
    have = {f.name for f in font_manager.fontManager.ttflist}
    for f in want:
        if f in have:
            plt.rcParams["font.sans-serif"] = [f]
            break
    plt.rcParams["axes.unicode_minus"] = False

    names = [r["model"] for r in rows]
    x = np.arange(len(names))

    # 图1：指标对比（Y 轴放大）
    metrics = [("test_top1", "Top-1 准确率"), ("precision_macro", "精确率 P (宏)"),
               ("recall_macro", "召回率 R (宏)"), ("f1_macro", "F1 值 (宏)")]
    vals = np.array([[r.get(k, 0) for k, _ in metrics] for r in rows])
    lo = max(0.0, np.floor((vals.min() - 0.03) * 100) / 100)
    hi = min(1.0, np.ceil((vals.max() + 0.02) * 100) / 100)
    if hi - lo < 0.05:
        hi = min(1.0, lo + 0.05)

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    colors = ["#2E5C8A", "#3E8E7E", "#C77D3A", "#8E4A8E"]
    w = 0.2
    for i, (k, lab) in enumerate(metrics):
        v = vals[:, i]
        bars = ax.bar(x + (i - 1.5) * w, v, w, label=lab, color=colors[i],
                      edgecolor="white", linewidth=0.6)
        for b, y in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, y + (hi - lo) * 0.02,
                    f"{y*100:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(lo, hi)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylabel("指标值（%）", fontsize=11)
    ax.set_title(f"图1  3 个模型在测试集上的指标对比（Y 轴 {lo:.2f}–{hi:.2f}）", fontsize=12.5)
    ax.legend(ncol=4, fontsize=9, loc="lower center")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    plt.tight_layout()
    p1 = out / "fig1_metrics.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 图2：精度-成本
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    cmap = plt.get_cmap("tab10")
    for i, r in enumerate(rows):
        ax.scatter(r["params_M"], r["test_top1"], s=max(80, r["params_M"] * 26),
                   color=cmap(i % 10), alpha=0.75, edgecolors="#222", linewidths=0.9, zorder=3)
        ax.annotate(f"{r['model']}\n{r['params_M']:.2f}M / {r['test_top1']*100:.2f}%",
                    (r["params_M"], r["test_top1"]), textcoords="offset points",
                    xytext=(11, -6), fontsize=8.6, zorder=4)
    ys = [r["test_top1"] for r in rows]
    pad = max(0.008, (max(ys) - min(ys)) * 0.5)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_xlim(0, max(r["params_M"] for r in rows) * 1.45)
    ax.set_xlabel("参数量（M）", fontsize=11.5)
    ax.set_ylabel("test Top-1 准确率", fontsize=11.5)
    ax.set_title("图2  精度—参数量权衡（气泡大小 = 参数量）", fontsize=12.5)
    ax.grid(alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    plt.tight_layout()
    p2 = out / "fig2_accuracy_params.png"
    fig.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 图3：最优模型混淆矩阵
    best = max(rows, key=lambda r: r["test_top1"])
    cm = np.array(best["confusion"], dtype=float)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0))
    for ax, data, fmt, title in ((axes[0], cm, "d", "图3a 混淆矩阵（计数）"),
                                 (axes[1], cmn, ".3f", "图3b 归一化（按行）")):
        im = ax.imshow(data, cmap="Blues", vmin=0, vmax=None if fmt == "d" else 1.0)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=30, ha="right", fontsize=9.5)
        ax.set_yticklabels(classes, fontsize=9.5)
        ax.set_xlabel("预测类别", fontsize=10.5)
        ax.set_ylabel("真实类别", fontsize=10.5)
        ax.set_title(title, fontsize=11.5)
        thr = data.max() * 0.55
        for i in range(len(classes)):
            for j in range(len(classes)):
                v = data[i, j]
                ax.text(j, i, f"{int(v)}" if fmt == "d" else f"{v:.3f}",
                        ha="center", va="center", fontsize=7.6,
                        color="white" if v > thr else "#222")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    acc = np.trace(cm) / cm.sum()
    fig.suptitle(f"图3  最优模型 {best['model']}（{best['params_M']:.2f}M）混淆矩阵   "
                 f"测试集 {int(cm.sum()):,} 张   Top-1 = {acc*100:.2f}%", fontsize=12.5, y=1.02)
    plt.tight_layout()
    p3 = out / "fig3_confusion_best.png"
    fig.savefig(p3, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 图4：汇总表
    cols = ["模型", "Top-1", "Top-5", "P(宏)", "R(宏)", "F1(宏)", "参数量(M)", "训练(min)"]
    data = [[r["model"],
             f"{r['test_top1']*100:.2f}%",
             f"{r['test_top5']*100:.2f}%" if isinstance(r["test_top5"], float) else "-",
             f"{r['precision_macro']*100:.2f}%", f"{r['recall_macro']*100:.2f}%",
             f"{r['f1_macro']*100:.2f}%", f"{r['params_M']:.2f}",
             f"{(r.get('train_minutes') or 0):.1f}"] for r in rows]
    fig, ax = plt.subplots(figsize=(11.2, 0.6 * len(data) + 2.0))
    ax.axis("off")
    ax.set_title("表1  模型对比实验结果（测试集，按 Top-1 降序）", fontsize=13, pad=14)
    tb = ax.table(cellText=data, colLabels=cols, loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(10.2)
    tb.scale(1, 1.7)
    for (row, col), cell in tb.get_celld().items():
        cell.set_edgecolor("#BBBBBB")
        cell.set_linewidth(0.7)
        if row == 0:
            cell.set_facecolor("#2E5C8A")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#E8F1FA" if row == 1 else
                               ("#F7F9FC" if row % 2 == 0 else "white"))
            if col == 0:
                cell.set_text_props(fontweight="bold")
    plt.tight_layout()
    p4 = out / "fig4_summary_table.png"
    fig.savefig(p4, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\n图表已生成:")
    for p in (p1, p2, p3, p4):
        print(f"  {p}")


if __name__ == "__main__":
    sys.exit(main())
