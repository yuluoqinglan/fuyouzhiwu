#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_loso_figures.py — 生成「留一传感器」跨设备实验的结果表与图

读取 runs/loso_<sensor>/ 下的训练元数据与测试指标，产出：
  fig1_loso_compare.png   4 折的「同设备 val vs 跨设备 test」对比（含落差标注）
  fig2_loso_confusion.png 最差那一折的混淆矩阵
  fig3_loso_table.png     结果总表
  loso_results.csv        汇总表
"""
import csv
import json
import sys
from pathlib import Path

WANT = ["sagem", "digital", "italdata", "biometrika"]
CN = {"sagem": "Sagem", "digital": "Digital",
      "italdata": "Italdata", "biometrika": "Biometrika"}
CLASS_CN = {"Live_真人活体": "真人", "Gelatin_明胶": "明胶",
            "Latex_乳胶": "乳胶", "Silicone_硅胶": "硅胶",
            "WoodGlue_木胶": "木胶"}


def load(runs: Path):
    out = []
    for k in WANT:
        d = runs / f"loso_{k}"
        meta = d / "resnet18" / "train_meta.json"
        tm = d / "eval" / "resnet18_test_metrics.json"
        if not (meta.exists() and tm.exists()):
            continue
        m = json.loads(meta.read_text(encoding="utf-8"))
        t = json.loads(tm.read_text(encoding="utf-8"))
        out.append({
            "sensor": k,
            "val": float(m.get("best_val_top1") or 0),
            "test": float(t.get("test_top1") or 0),
            "f1": float(t.get("f1_macro") or 0),
            "per_class": t.get("per_class", {}),
            "confusion": t.get("confusion"),
            "labels": t.get("labels"),
            "n_test": t.get("n_test"),
        })
    return out


def main():
    runs = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        r"D:\毕设代码\fingerprint-liveness\runs")
    res = load(runs)
    if not res:
        print("没有可用的 loso_* 结果")
        return 2

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager
    for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if f in {x.name for x in font_manager.fontManager.ttflist}:
            plt.rcParams["font.sans-serif"] = [f]
            break
    plt.rcParams["axes.unicode_minus"] = False

    # ---------- CSV ----------
    csvp = runs / "loso_results.csv"
    with open(csvp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["留出传感器", "同设备val", "跨设备test", "落差", "宏F1", "测试样本数"])
        for r in res:
            w.writerow([CN[r["sensor"]], f"{r['val']:.4f}", f"{r['test']:.4f}",
                        f"{r['val']-r['test']:.4f}", f"{r['f1']:.4f}", r["n_test"]])
    print(f"CSV: {csvp}")

    names = [CN[r["sensor"]] for r in res]
    val = np.array([r["val"] for r in res]) * 100
    tst = np.array([r["test"] for r in res]) * 100
    x = np.arange(len(res))

    # ---------- 图1：对比柱状 ----------
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    wd = 0.36
    b1 = ax.bar(x - wd / 2, val, wd, label="同设备（见过的 3 种传感器）",
                color="#4C78A8", edgecolor="white")
    b2 = ax.bar(x + wd / 2, tst, wd, label="跨设备（留出的传感器，未见过）",
                color="#E45756", edgecolor="white")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1,
                f"{b.get_height():.1f}", ha="center", fontsize=10)
    for i, b in enumerate(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1,
                f"{b.get_height():.1f}", ha="center", fontsize=10)
        drop = val[i] - tst[i]
        ax.annotate(f"↓{drop:.1f}",
                    xy=(x[i], max(val[i], tst[i]) + 7), ha="center",
                    fontsize=11, color="#B23A48", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"留出 {n}" for n in names], fontsize=11)
    ax.set_ylabel("Top-1 准确率 (%)", fontsize=12)
    ax.set_ylim(0, 108)
    ax.axhline(20, ls="--", lw=1, color="gray")
    ax.text(len(res) - 0.5, 21.5, "随机水平 20%", fontsize=9, color="gray", ha="right")
    ax.set_title("图1  留一传感器（跨设备）泛化：同设备 vs 跨设备准确率",
                 fontsize=13.5)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(axis="y", alpha=0.3, ls="--")
    ax.set_axisbelow(True)
    plt.tight_layout()
    p1 = runs / "fig1_loso_compare.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"图1: {p1}")

    # ---------- 图2：最差那折的混淆矩阵 ----------
    worst = min(res, key=lambda r: r["test"])
    cm = np.array(worst["confusion"], dtype=float)
    labels = [CLASS_CN.get(l, l) for l in worst["labels"]]
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax2, data, fmt, title in (
            (axes[0], cm, "d", "图2a 混淆矩阵（计数）"),
            (axes[1], cmn, ".2f", "图2b 归一化（按真实类）")):
        im = ax2.imshow(data, cmap="OrRd", vmin=0,
                        vmax=None if fmt == "d" else 1.0)
        ax2.set_xticks(range(len(labels)))
        ax2.set_yticks(range(len(labels)))
        ax2.set_xticklabels(labels, fontsize=10)
        ax2.set_yticklabels(labels, fontsize=10)
        ax2.set_xlabel("预测类别", fontsize=11)
        ax2.set_ylabel("真实类别", fontsize=11)
        ax2.set_title(title, fontsize=11.5)
        thr = data.max() * 0.55
        for i in range(len(labels)):
            for j in range(len(labels)):
                v = data[i, j]
                ax2.text(j, i, (f"{int(v)}" if fmt == "d" else f"{v:.2f}"),
                         ha="center", va="center", fontsize=9,
                         color="white" if v > thr else "#222")
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    fig.suptitle(f"图2  最差折：留出 {CN[worst['sensor']]}（跨设备 Top-1 = "
                 f"{worst['test']*100:.2f}%）", fontsize=13)
    plt.tight_layout()
    p2 = runs / "fig2_loso_confusion.png"
    fig.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"图2: {p2}")

    # ---------- 图3：结果总表 ----------
    cols = ["留出传感器", "同设备 val", "跨设备 test", "落差", "宏 F1", "测试样本"]
    rows = [[CN[r["sensor"]], f"{r['val']*100:.2f}%", f"{r['test']*100:.2f}%",
             f"↓{(r['val']-r['test'])*100:.2f}", f"{r['f1']*100:.2f}%",
             str(r["n_test"])] for r in res]
    avg_v = np.mean(val)
    avg_t = np.mean(tst)
    rows.append(["平均", f"{avg_v:.2f}%", f"{avg_t:.2f}%",
                 f"↓{avg_v-avg_t:.2f}", "—", str(sum(r['n_test'] for r in res))])
    fig, ax = plt.subplots(figsize=(10.2, 0.62 * len(rows) + 1.9))
    ax.axis("off")
    ax.set_title("表1  留一传感器跨设备泛化实验结果（ResNet18, 10 轮）",
                 fontsize=13, pad=14)
    tb = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(10.5)
    tb.scale(1, 1.85)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#BBBBBB")
        if r == 0:
            cell.set_facecolor("#4C78A8")
            cell.set_text_props(color="white", fontweight="bold")
        elif r == len(rows):
            cell.set_facecolor("#F2F2F2")
            cell.set_text_props(fontweight="bold")
        elif c == 3:
            cell.set_facecolor("#FDE8E8")
    plt.tight_layout()
    p3 = runs / "fig3_loso_table.png"
    fig.savefig(p3, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"图3: {p3}")

    print("\n=== 汇总 ===")
    print(f"{'留出传感器':<12}{'同设备':>9}{'跨设备':>9}{'落差':>9}{'宏F1':>9}")
    for r in res:
        print(f"{CN[r['sensor']]:<12}{r['val']*100:>8.2f}%{r['test']*100:>8.2f}%"
              f"{'↓'+(str(round((r['val']-r['test'])*100,2))):>9}{r['f1']*100:>8.2f}%")
    print(f"{'平均':<12}{avg_v:>8.2f}%{avg_t:>8.2f}%{'↓'+str(round(avg_v-avg_t,2)):>9}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
