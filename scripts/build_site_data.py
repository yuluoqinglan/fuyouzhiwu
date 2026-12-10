#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""build_site_data.py —— 生成作品集静态页面所需的数据与素材

产出（全部静态、可托管到 GitHub Pages）：
    docs/site/data.js        页面数据（示例图识别结果、阈值-指标扫描、指标 JSON）
    docs/site/assets/*.png   图表
    docs/site/assets/samples 示例指纹图

为什么要单独跑一遍而不是直接抄报告里的数字：
    作品集页面上的「交互演示」必须来自真实推理，否则就是把论文数字搬到网页上。
    这里用最终权重重新跑一遍 8 张示例图与测试集第一级概率，页面上的每个数字都能复现。

用法:
    python scripts/build_site_data.py
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fplib import CascadePredictor, SingleStagePredictor           # noqa: E402
from fplib.predictor import CLASS_ZH                              # noqa: E402

L1_W = ROOT / "runs" / "two_stage_L1" / "efficientnet_b0" / "best.pt"
L2_W = ROOT / "runs" / "two_stage_L2" / "efficientnet_b0" / "best.pt"
FLAT_W = ROOT / "runs" / "fp8_3models" / "mobilenet_v3_large" / "best.pt"

DATA = Path(r"D:\数据集文件\指纹\livdet13_stage1")
DATA8 = Path(r"D:\数据集文件\指纹\livdet13_cls")
DEMO = ROOT / "data" / "demo"
FIG = ROOT / "docs" / "figures"
MET = ROOT / "docs" / "metrics"
SITE = ROOT / "docs" / "site"
ASSETS = SITE / "assets"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------- 数据集
class ImageList(Dataset):
    def __init__(self, files: list[Path], tf):
        self.files = files
        self.tf = tf

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert("RGB")
        return self.tf(img), i


def list_split(split: str) -> tuple[list[Path], list[int]]:
    """返回 (图片路径, 是否为真人) —— 目录名 1_Real / 2_Fake。"""
    files, labels = [], []
    for cls, is_real in (("1_Real", 1), ("2_Fake", 0)):
        d = DATA / split / cls
        for f in sorted(d.glob("*")):
            if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                files.append(f)
                labels.append(is_real)
    return files, labels


@torch.inference_mode()
def p_real_over_test(l1: SingleStagePredictor) -> tuple[np.ndarray, np.ndarray]:
    """在测试集上算第一级的 p(真人)，用于画 FAR/FRR 阈值曲线。"""
    files, labels = list_split("test")
    ds = ImageList(files, l1.tf)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4,
                    pin_memory=(DEVICE == "cuda"))
    real_idx = next(i for i, c in enumerate(l1.classes) if "real" in c.lower())
    out = np.zeros(len(ds), dtype=np.float32)
    for xb, idx in dl:
        xb = xb.to(DEVICE, non_blocking=True)
        prob = torch.softmax(l1.model(xb), dim=1)[:, real_idx]
        out[idx.numpy()] = prob.float().cpu().numpy()
    return out, np.asarray(labels, dtype=np.int8)


def sweep(p_real: np.ndarray, is_real: np.ndarray) -> list[dict]:
    """对阈值做扫描：FAR / FRR / 准确率。判真人 = p_real >= thr。"""
    rows = []
    for thr in np.round(np.arange(0.05, 0.951, 0.01), 2):
        pred_real = p_real >= thr
        tp = int(np.sum(pred_real & (is_real == 1)))     # 真人判对
        fn = int(np.sum(~pred_real & (is_real == 1)))    # 真人误判伪造 → FRR
        tn = int(np.sum(~pred_real & (is_real == 0)))    # 伪造判对
        fp = int(np.sum(pred_real & (is_real == 0)))     # 伪造误判真人 → FAR
        n_real, n_fake = int((is_real == 1).sum()), int((is_real == 0).sum())
        rows.append({
            "thr": float(thr),
            "far": round(fp / max(1, n_fake), 4),
            "frr": round(fn / max(1, n_real), 4),
            "acc": round((tp + tn) / max(1, len(is_real)), 4),
        })
    return rows


# --------------------------------------------------------------------- 示例图
def demo_results(cascade: CascadePredictor, flat: SingleStagePredictor) -> list[dict]:
    files = sorted([f for f in DEMO.glob("*") if f.suffix.lower() in {".jpg", ".png", ".bmp"}])
    rows = []
    for f in files:
        img = Image.open(f).convert("RGB")
        t0 = time.perf_counter()
        c = cascade.predict(img)
        ms = (time.perf_counter() - t0) * 1000
        fl = flat.predict(img)
        truth = f.stem.split("_")[0]
        truth_is_live = (truth == "Live")
        pred = c.get("pred", "")
        live_ok = bool(c["is_live"] == truth_is_live)              # 活体判定是否正确
        mat_ok = truth_is_live or pred.split("_")[0] == truth      # 材料识别是否正确
        rows.append({
            "file": f.name,
            "asset": "assets/samples/" + f.name,
            "truth": truth,
            "truth_zh": CLASS_ZH.get(truth, truth),
            "is_live": bool(c["is_live"]),
            "p_real": c["stage1"]["p_real"],
            "material": c.get("pred_zh", "—"),
            "material_label": pred,
            "conf": c.get("conf", 0.0),
            "topk": c.get("topk", []),
            "flat_pred_zh": fl["pred_zh"],
            "flat_conf": fl["conf"],
            "latency_ms": round(ms, 1),
            "live_ok": live_ok,
            "mat_ok": mat_ok,
            "ok": live_ok and mat_ok,
        })
    return rows


def benchmark(cascade: CascadePredictor, n: int = 40) -> dict:
    """顺序单张推理的延迟分布（网页上「平均 xx ms/张」的出处）。"""
    files, _ = list_split("test")
    files = files[:n]
    lat = []
    for f in files:
        img = Image.open(f).convert("RGB")
        t0 = time.perf_counter()
        cascade.predict(img)
        lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    return {
        "n": len(lat),
        "mean_ms": round(float(np.mean(lat)), 1),
        "p50_ms": round(float(np.percentile(lat, 50)), 1),
        "p95_ms": round(float(np.percentile(lat, 95)), 1),
        "fps": round(1000.0 / float(np.mean(lat)), 1),
        "device": str(DEVICE),
    }


# --------------------------------------------------------------------- 素材
def copy_assets() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / "samples").mkdir(exist_ok=True)
    keep = [
        "01_扁平8类_三模型指标对比.png",
        "03_扁平8类_最优模型混淆矩阵.png",
        "09_两级_端到端混淆矩阵.png",
        "10_两级_各阶段准确率.png",
        "13_八类样张总览.png",
    ]
    for name in keep:
        src = FIG / name
        if src.exists():
            shutil.copy2(src, ASSETS / name)
    for f in DEMO.glob("*"):
        if f.suffix.lower() in {".jpg", ".png", ".bmp"}:
            shutil.copy2(f, ASSETS / "samples" / f.name)


def load_json(p: Path) -> dict:
    # 这些 JSON 由 PowerShell 侧脚本写成，可能带 UTF-8 BOM，用 utf-8-sig 兼容
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else {}


# --------------------------------------------------------------------- 主流程
def main() -> None:
    print(f"设备: {DEVICE}")
    print("加载模型…")
    cascade = CascadePredictor(L1_W, L2_W, device=DEVICE)
    flat = SingleStagePredictor(FLAT_W, device=DEVICE)

    print("统计测试集第一级概率（2085 张）…")
    p_real, is_real = p_real_over_test(cascade.l1)
    thr_rows = sweep(p_real, is_real)
    n_real, n_fake = int((is_real == 1).sum()), int((is_real == 0).sum())
    print(f"  real={n_real} fake={n_fake}  p_real 均值 real={p_real[is_real==1].mean():.4f} "
          f"fake={p_real[is_real==0].mean():.4f}")

    print("示例图推理…")
    demos = demo_results(cascade, flat)
    for d in demos:
        flag = "✔" if d["ok"] else ("△" if d["live_ok"] else "✘")
        print(f"  {flag} {d['file']:<28} → {d['material']} "
              f"({d['conf']:.2%})  p_real={d['p_real']:.4f}")
    print(f"  活体判定 {sum(d['live_ok'] for d in demos)}/{len(demos)} 正确，"
          f"材料识别 {sum(d['mat_ok'] for d in demos)}/{len(demos)} 正确")

    print("延迟基准…")
    bench = benchmark(cascade)
    print(f"  平均 {bench['mean_ms']} ms  P95 {bench['p95_ms']} ms  {bench['fps']} FPS")

    copy_assets()

    counts: dict[str, dict] = {}
    for split in ("train", "test"):
        counts[split] = {}
        for d in sorted((DATA8 / split).iterdir()):
            if d.is_dir():
                counts[split][d.name] = len(list(d.glob("*")))

    data = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "device": str(DEVICE),
        "dataset": {
            "name": "LivDet 2013",
            "sensors": ["Biometrika", "Digital", "Italdata", "Sagem"],
            "n_train": 11503,
            "n_val": 3254,
            "n_test": 2085,
            "counts": counts,
        },
        "demos": demos,
        "demo_summary": {
            "n": len(demos),
            "live_ok": sum(d["live_ok"] for d in demos),
            "mat_ok": sum(d["mat_ok"] for d in demos),
        },
        "threshold_sweep": thr_rows,
        "test_probs": {
            "summary": {
                "n_real": n_real,
                "n_fake": n_fake,
                "mean_p_real_real": round(float(p_real[is_real == 1].mean()), 4),
                "mean_p_real_fake": round(float(p_real[is_real == 0].mean()), 4),
                "hist": {
                    "bins": [round(b, 2) for b in np.arange(0, 1.01, 0.05).tolist()],
                    "real": np.histogram(p_real[is_real == 1], bins=np.arange(0, 1.05, 0.05))[0].tolist(),
                    "fake": np.histogram(p_real[is_real == 0], bins=np.arange(0, 1.05, 0.05))[0].tolist(),
                },
            }
        },
        "benchmark": bench,
        "metrics": {
            "cascade": load_json(MET / "cascade_e2e.json"),
            "stage1": load_json(MET / "stage1_efficientnet_b0_test_metrics.json"),
            "stage2": load_json(MET / "stage2_efficientnet_b0_test_metrics.json"),
            "flat8": {
                "mobilenet_v3_large": load_json(MET / "flat8_mobilenet_v3_large_test_metrics.json"),
                "efficientnet_b0": load_json(MET / "flat8_efficientnet_b0_test_metrics.json"),
                "resnet18": load_json(MET / "flat8_resnet18_test_metrics.json"),
            },
            "loso": load_json(MET / "loso_summary.json"),
        },
    }

    SITE.mkdir(parents=True, exist_ok=True)
    js = "window.PORTFOLIO_DATA = " + json.dumps(data, ensure_ascii=False, indent=1) + ";\n"
    (SITE / "data.js").write_text(js, encoding="utf-8")
    print(f"\n已写出 {SITE / 'data.js'}  ({len(js) / 1024:.1f} KB)")
    print(f"素材目录 {ASSETS}")


if __name__ == "__main__":
    main()
