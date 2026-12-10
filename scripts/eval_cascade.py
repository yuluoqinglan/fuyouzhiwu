#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
eval_cascade.py — 两级（级联）分类评估

流程
----
        输入指纹图
           ↓
   [第一级] 活体检测：Real / Fake
           ↓ Real ──────────────→ 输出「真人」
           ↓ Fake
   [第二级] 材料识别：7 种材料之一
           ↓
        输出「某种伪造材料」

与扁平 8 类的区别
----------------
扁平方案：一个模型直接输出 8 类。
级联方案：两个模型，第一级只管真假（二分类），第二级只在假的里面分材料。

评估指标
--------
· 第一级：准确率、灵敏度(Sensitivity, 假的召回)、特异度(Specificity, 真的召回)、
          FAR(假指纹被误判为真的比例)、FRR(真指纹被误判为假的比例)
· 第二级：在「真实的伪造样本」上的材料识别准确率
· 端到端：8 类整体准确率（可与扁平方案直接比较）

用法:
    python eval_cascade.py \
        --l1-runs "runs/two_stage_L1" --l2-runs "runs/two_stage_L2" \
        --data "D:\\数据集文件\\指纹\\livdet13_cls" \
        --aug-mode finger --out "runs/two_stage_eval"
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).parent))
from train_cls import IMAGENET_MEAN, IMAGENET_STD, build_model  # noqa: E402

LIVE_NAME = "Live_真人活体"


def pick_best(run_root: Path):
    """在多个模型中挑验证集最好的一个"""
    best = None
    for d in sorted(x for x in run_root.iterdir() if x.is_dir()):
        ck = d / "best.pt"
        if not ck.exists():
            continue
        c = torch.load(ck, map_location="cpu", weights_only=False)
        if best is None or c["val_top1"] > best[0]["val_top1"]:
            best = (c, d.name, ck)
    return best


def load_model(ckpt_path: Path, device):
    c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = build_model(c["model"], len(c["classes"]), pretrained=False)
    m.load_state_dict(c["state_dict"])
    m.to(device).eval()
    return m, c["classes"], c["model"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1-runs", required=True)
    ap.add_argument("--l2-runs", required=True)
    ap.add_argument("--data", required=True, help="8 类数据集根目录")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--aug-mode", dest="aug_mode", default="finger",
                    choices=["default", "finger", "plain"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    b1 = pick_best(Path(args.l1_runs))
    b2 = pick_best(Path(args.l2_runs))
    if not b1 or not b2:
        print("[错误] 找不到第一级或第二级的 best.pt")
        return 2
    m1, cls1, n1 = load_model(b1[2], device)
    m2, cls2, n2 = load_model(b2[2], device)
    print(f"第一级模型: {n1}  ({b1[0]['val_top1']*100:.2f}% val)  类别={cls1}")
    print(f"第二级模型: {n2}  ({b2[0]['val_top1']*100:.2f}% val)  类别={cls2}")

    # 找出 Real / Fake 的下标
    i_real = next(i for i, c in enumerate(cls1) if "Real" in c)
    i_fake = next(i for i, c in enumerate(cls1) if "Fake" in c)

    # 数据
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
    ds = datasets.ImageFolder(Path(args.data) / "test", tf)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True)
    true_names = ds.classes
    print(f"测试集: {len(ds)} 张，8 类 = {true_names}\n")

    n = len(ds)
    l1_correct = 0
    # 混淆计数
    tp = fp = tn = fn = 0          # 以 Fake 为正类
    l2_correct = 0
    l2_total = 0
    end_correct = 0
    cm = [[0] * len(true_names) for _ in range(len(true_names))]
    idx_to_true = {i: t for i, t in enumerate(true_names)}

    with torch.no_grad():
        ptr = 0
        for x, y in dl:
            x = x.to(device)
            l1 = m1(x)
            p1 = l1.argmax(1)                      # 0=Real, 1=Fake
            # 第二级对所有图都算一次（简单起见），只在需要时使用
            l2 = m2(x)
            p2 = l2.argmax(1)
            for k in range(x.size(0)):
                gt = idx_to_true[int(y[k])]
                is_true_fake = (gt != LIVE_NAME)

                pred_fake = (int(p1[k]) == i_fake)
                # 第一级混淆统计
                if is_true_fake and pred_fake:
                    tp += 1
                elif is_true_fake and not pred_fake:
                    fn += 1
                elif (not is_true_fake) and pred_fake:
                    fp += 1
                else:
                    tn += 1
                if pred_fake == is_true_fake:
                    l1_correct += 1

                # 最终预测
                if pred_fake:
                    final = cls2[int(p2[k])]
                    if is_true_fake:
                        l2_total += 1
                        if final == gt:
                            l2_correct += 1
                else:
                    final = LIVE_NAME

                if final == gt:
                    end_correct += 1
                if final in true_names and gt in true_names:
                    cm[true_names.index(gt)][true_names.index(final)] += 1

    l1_acc = l1_correct / n
    sens = tp / max(1, tp + fn)      # 假指纹检出率
    spec = tn / max(1, tn + fp)      # 真指纹正确放行率
    # 混淆矩阵以「伪造」为正类：tp=伪造→伪造，fn=伪造→真人，fp=真人→伪造，tn=真人→真人
    far = fn / max(1, tp + fn)       # FAR 认假率：伪造样本被当成真人（安全风险）
    frr = fp / max(1, fp + tn)       # FRR 拒真率：真人被误判为伪造（体验损失）
    l2_acc = l2_correct / max(1, l2_total)
    end_acc = end_correct / n

    print("=" * 62)
    print("第一级 · 活体检测（Real / Fake）")
    print("=" * 62)
    print(f"  准确率      : {l1_acc*100:.2f}%")
    print(f"  灵敏度(假检出): {sens*100:.2f}%")
    print(f"  特异度(真放行): {spec*100:.2f}%")
    print(f"  FAR 假当真   : {far*100:.2f}%   ({fn}/{tp+fn} 个伪造样本被放过)")
    print(f"  FRR 真当假   : {frr*100:.2f}%   ({fp}/{fp+tn} 个真人样本被误拒)")
    print(f"  混淆: TP={tp} FN={fn} FP={fp} TN={tn}")

    print()
    print("=" * 62)
    print("第二级 · 材料识别（仅对真实伪造样本）")
    print("=" * 62)
    print(f"  样本数 {l2_total}，准确率 {l2_acc*100:.2f}%")

    print()
    print("=" * 62)
    print("端到端（8 类整体）")
    print("=" * 62)
    print(f"  级联准确率: {end_acc*100:.2f}%   （扁平 8 类基线 95.35%）")

    print("\n逐类召回（级联）:")
    for i, t in enumerate(true_names):
        row = sum(cm[i])
        print(f"  {t:<22} {cm[i][i]:>4}/{row:<4} = {cm[i][i]/max(1,row)*100:5.1f}%")

    result = {
        "l1_model": n1, "l2_model": n2,
        "l1_classes": cls1, "l2_classes": cls2,
        "n_test": n,
        "l1": {"accuracy": l1_acc, "sensitivity": sens, "specificity": spec,
               "far": far, "frr": frr, "tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "l2": {"accuracy": l2_acc, "n": l2_total},
        "end_to_end": {"accuracy": end_acc,
                       "flat_baseline": 0.9535},
        "confusion": cm, "labels": true_names,
    }
    (out / "cascade_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib import font_manager
        for f in ("Microsoft YaHei", "SimHei"):
            if f in {x.name for x in font_manager.fontManager.ttflist}:
                plt.rcParams["font.sans-serif"] = [f]
                break
        plt.rcParams["axes.unicode_minus"] = False

        short = [t.split("_")[0] for t in true_names]
        arr = np.array(cm, dtype=float)
        arrn = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1)

        fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
        for ax, data, fmt, title in (
                (axes[0], arr, "d", "级联混淆矩阵（计数）"),
                (axes[1], arrn, ".2f", "级联混淆矩阵（归一化）")):
            im = ax.imshow(data, cmap="BuGn", vmin=0, vmax=None if fmt == "d" else 1.0)
            ax.set_xticks(range(len(short)))
            ax.set_yticks(range(len(short)))
            ax.set_xticklabels(short, rotation=45, ha="right", fontsize=9)
            ax.set_yticklabels(short, fontsize=9)
            ax.set_xlabel("预测类别", fontsize=10)
            ax.set_ylabel("真实类别", fontsize=10)
            ax.set_title(title, fontsize=11.5)
            thr = data.max() * 0.55
            for i in range(len(short)):
                for j in range(len(short)):
                    v = data[i, j]
                    if v == 0 and fmt == "d":
                        continue
                    ax.text(j, i, (f"{int(v)}" if fmt == "d" else f"{v:.2f}"),
                            ha="center", va="center", fontsize=8,
                            color="white" if v > thr else "#222")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        fig.suptitle(f"图1  级联方案混淆矩阵 | 端到端 {end_acc*100:.2f}%"
                     f"（扁平 8 类 95.35%）| L1 用 {n1}，L2 用 {n2}", fontsize=12.5)
        plt.tight_layout()
        p1 = out / "fig1_cascade_confusion.png"
        fig.savefig(p1, dpi=200, bbox_inches="tight")
        plt.close(fig)

        # 汇总柱状
        fig, ax = plt.subplots(figsize=(8.6, 5.4))
        names = ["L1 活体检测", "L2 材料识别\n(仅伪造样本)", "级联 端到端\n(8 类)", "扁平 8 类\n(单模型基线)"]
        vals = [l1_acc * 100, l2_acc * 100, end_acc * 100, 95.35]
        colors = ["#4C78A8", "#59A14F", "#E45756", "#B0B0B0"]
        bars = ax.bar(names, vals, color=colors, edgecolor="white", width=0.62)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f}%",
                    ha="center", fontsize=11, fontweight="bold")
        ax.set_ylim(0, 108)
        ax.set_ylabel("准确率 (%)", fontsize=12)
        ax.set_title("图2  两级（级联）方案各阶段准确率", fontsize=13)
        ax.grid(axis="y", alpha=0.3, ls="--")
        ax.set_axisbelow(True)
        plt.tight_layout()
        p2 = out / "fig2_cascade_stages.png"
        fig.savefig(p2, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"\n图: {p1}\n    {p2}")
    except Exception as e:
        print(f"[图生成失败] {e}")

    print(f"\n指标: {out / 'cascade_metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
