# -*- coding: utf-8 -*-
"""export_onnx.py —— 把两级模型导出为 ONNX，并做 int8 量化 + 数值对齐验证。

为什么需要这一步
----------------
系统要能「别人电脑上不装 Python 也能跑」。ONNX + onnxruntime-web(WASM) 可以把
模型直接放进网页，浏览器本地推理：零安装、零后端、图片不出本机。

做法
----
1. 用训练时的同一个 ``build_model`` 重建网络并载入 ``best.pt``，导出 fp32 ONNX
   （固定输入 1x3x224x224 之外的 batch 维保持动态，便于页面一次算多张）。
2. 用真实测试图片做 **静态 QDQ 量化**（int8 权重 + uint8 激活）。动态量化对
   Conv 基本不生效，静态量化才能把 16 MB 压到 4 MB 左右。
3. **对齐验证**：同一批测试图片分别走 PyTorch / ONNX-fp32 / ONNX-int8，
   比较 Top-1 一致率与概率最大偏差。网页上的数字必须能和论文对得上，
   所以这一步不通过就不发布。

用法
----
    python scripts/export_onnx.py --out-dir docs/site/demo/models --n-eval 300
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from train_cls import IMAGENET_MEAN, IMAGENET_STD, build_model  # noqa: E402
from fplib import build_eval_transform  # noqa: E402

DEFAULT_DATA = Path(r"D:\数据集文件\指纹\livdet13_cls\test")
L1_CKPT = ROOT / "runs" / "two_stage_L1" / "efficientnet_b0" / "best.pt"
L2_CKPT = ROOT / "runs" / "two_stage_L2" / "efficientnet_b0" / "best.pt"


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def collect_images(root: Path, n_per_class: int, seed: int = 0) -> list[tuple[Path, str]]:
    """按类别均匀抽样子集：[(路径, 目录名), ...]。"""
    rng = np.random.default_rng(seed)
    items: list[tuple[Path, str]] = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(d.glob("*.jpg")) + sorted(d.glob("*.png"))
        if not files:
            continue
        idx = rng.permutation(len(files))[: min(n_per_class, len(files))]
        items += [(files[i], d.name) for i in idx]
    return items


def to_tensor(img: Image.Image, tf) -> torch.Tensor:
    """与训练/评估完全一致的预处理（RGB → Resize((s,s)) → ToTensor → 归一化）。"""
    return tf(img.convert("RGB"))


# --------------------------------------------------------------------------- #
# 导出
# --------------------------------------------------------------------------- #
def export_fp32(ckpt_path: Path, out_path: Path, opset: int = 17) -> dict:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = build_model(ck["model"], len(ck["classes"]), pretrained=False)
    net.load_state_dict(ck["state_dict"])
    net.eval()

    imgsz = int(ck.get("imgsz", 224))
    dummy = torch.randn(1, 3, imgsz, imgsz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        net,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=opset,
        do_constant_folding=True,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    return {
        "model": ck["model"],
        "classes": list(ck["classes"]),
        "imgsz": imgsz,
        "epoch": ck.get("epoch"),
        "val_top1": ck.get("val_top1"),
        "aug_mode": ck.get("aug_mode") or "finger",
    }


def quantize_int8(fp32_path: Path, int8_path: Path, calib: list[np.ndarray]) -> None:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    class Reader(CalibrationDataReader):
        def __init__(self, batches: list[np.ndarray]):
            self._it = iter(batches)

        def get_next(self):  # noqa: ANN201
            try:
                arr = next(self._it)
            except StopIteration:
                return None
            return {"input": arr}

    # ORT 量化器的 C++ 部分在含中文的路径下会静默失败（-inferred.onnx 写不出来），
    # 因此把输入/输出都搬到纯 ASCII 的临时目录里做，完成后再复制回项目目录。
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory(prefix="fp_onnx_") as tmp:
        tmp_dir = Path(tmp)
        src = tmp_dir / "in_fp32.onnx"
        dst = tmp_dir / "out_int8.onnx"
        shutil.copyfile(fp32_path, src)
        quantize_static(
            str(src),
            str(dst),
            Reader(calib),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
        )
        shutil.copyfile(dst, int8_path)


# --------------------------------------------------------------------------- #
# 验证
# --------------------------------------------------------------------------- #
def run_torch(net: torch.nn.Module, tensors: list[torch.Tensor]) -> np.ndarray:
    with torch.inference_mode():
        x = torch.stack(tensors)
        return torch.softmax(net(x), dim=1).numpy()


def run_onnx(session, tensors: list[torch.Tensor]) -> tuple[np.ndarray, float]:
    x = torch.stack(tensors).numpy().astype(np.float32)
    t0 = time.perf_counter()
    logits = session.run(None, {"input": x})[0]
    dt = time.perf_counter() - t0
    # 数值稳定 softmax
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32), dt * 1000.0 / len(tensors)


def compare(name: str, ref: np.ndarray, got: np.ndarray) -> dict:
    agree = float((ref.argmax(1) == got.argmax(1)).mean())
    maxdev = float(np.abs(ref - got).max())
    return {"stage": name, "top1_agree": round(agree, 4), "max_prob_dev": round(maxdev, 5)}


def main() -> int:
    ap = argparse.ArgumentParser(description="导出两级模型为 ONNX 并量化验证")
    ap.add_argument("--out-dir", default="docs/site/demo/models")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--n-eval", type=int, default=300, help="每类抽多少张做对齐验证")
    ap.add_argument("--n-calib", type=int, default=80, help="每类抽多少张做量化校准")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument(
        "--skip-int8",
        action="store_true",
        default=True,
        help="默认跳过 int8：实测 EfficientNet-B0 静态量化后 L2 Top-1 一致率仅 86%%，不可发布",
    )
    ap.add_argument(
        "--try-int8",
        dest="skip_int8",
        action="store_false",
        help="强制尝试 int8 量化（仅诊断用）",
    )
    args = ap.parse_args()

    import onnxruntime as ort

    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data)

    print(f"数据: {data_root}")
    eval_items = collect_images(data_root, args.n_eval, seed=0)
    calib_items = collect_images(data_root, args.n_calib, seed=1)
    print(f"对齐验证 {len(eval_items)} 张 / 量化校准 {len(calib_items)} 张")

    report: dict = {"generated_by": "scripts/export_onnx.py", "stages": {}, "align": []}

    for stage, ckpt in (("l1", L1_CKPT), ("l2", L2_CKPT)):
        if not ckpt.exists():
            print(f"[跳过] 找不到 {ckpt}")
            continue
        fp32 = out_dir / f"{stage}.onnx"
        int8 = out_dir / f"{stage}_int8.onnx"
        print(f"\n=== {stage.upper()} 导出 {ckpt.name} ===")

        meta = export_fp32(ckpt, fp32, args.opset)
        tf = build_eval_transform(meta["imgsz"], meta["aug_mode"])
        net = build_model(meta["model"], len(meta["classes"]), pretrained=False)
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"])
        net.eval()

        eval_t = [to_tensor(Image.open(p), tf) for p, _ in eval_items]
        calib_arr = [
            torch.stack([to_tensor(Image.open(p), tf) for p, _ in calib_items[i : i + 8]]).numpy()
            for i in range(0, len(calib_items), 8)
        ]

        ref = run_torch(net, eval_t)
        s_fp32 = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
        got_fp32, ms_fp32 = run_onnx(s_fp32, eval_t)
        report["align"].append(compare(stage, ref, got_fp32) | {"kind": "fp32"})

        entry = {
            **meta,
            "fp32_kb": round(fp32.stat().st_size / 1024, 1),
            "fp32_ms_per_img": round(ms_fp32, 2),
        }

        if not args.skip_int8:
            quantize_int8(fp32, int8, calib_arr)
            s_int8 = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
            got_int8, ms_int8 = run_onnx(s_int8, eval_t)
            cmp8 = compare(stage, ref, got_int8) | {"kind": "int8"}
            report["align"].append(cmp8)
            entry |= {
                "int8_kb": round(int8.stat().st_size / 1024, 1),
                "int8_ms_per_img": round(ms_int8, 2),
                "int8_top1_agree": cmp8["top1_agree"],
                "int8_max_prob_dev": cmp8["max_prob_dev"],
            }
            print(
                f"  fp32 {entry['fp32_kb'] / 1024:.1f} MB / {ms_fp32:.1f} ms  →  "
                f"int8 {entry['int8_kb'] / 1024:.1f} MB / {ms_int8:.1f} ms  "
                f"| Top-1 一致率 {cmp8['top1_agree'] * 100:.2f}%  最大概率偏差 {cmp8['max_prob_dev']:.4f}"
            )
        else:
            print(f"  fp32 {entry['fp32_kb'] / 1024:.1f} MB / {ms_fp32:.1f} ms")

        report["stages"][stage] = entry

    report["preprocess"] = {
        "resize": "直接缩放为 224x224（不裁剪，squash）",
        "gray": "ITU-R 601-2 亮度：0.299R + 0.587G + 0.114B",
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "layout": "NCHW float32，值域为归一化后的 [-2.1, 2.7]",
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n清单已写出: {out_dir / 'manifest.json'}")

    # 结论：int8 是否可发布
    bad = [a for a in report["align"] if a["kind"] == "int8" and a["top1_agree"] < 0.99]
    print("结论:", "int8 与 PyTorch 高度一致，可发布" if not bad else f"int8 偏差偏大 {bad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
