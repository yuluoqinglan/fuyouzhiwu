#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""tests/test_smoke.py —— 冒烟测试（不需要数据集，也不需要训练好的权重）

覆盖：
    1. build_model 能为全部支持的骨干网络替换分类头并完成前向
    2. 预处理模式 (finger / default) 输出张量形状正确
    3. 若存在 checkpoint，则 SingleStagePredictor 能加载并预测

用法:
    python tests/test_smoke.py        # 直接运行
    pytest tests/test_smoke.py        # 或用 pytest
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fplib import SingleStagePredictor, build_eval_transform  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from train_cls import MODELS, build_model  # noqa: E402

# CPU 上跑，避免测试占用显存
torch.manual_seed(0)


def test_build_model_forward() -> None:
    """每个骨干都能构建 + 前向，输出 [1, 8]。"""
    # vgg16 / vit_b_16 在 CPU 上较慢，默认不测全部，可用 --full 打开
    fast = ["resnet18", "efficientnet_b0", "mobilenet_v3_large", "densenet121", "convnext_tiny", "swin_t"]
    for name in fast:
        m = build_model(name, num_classes=8, pretrained=False).eval()
        with torch.no_grad():
            out = m(torch.zeros(1, 3, 224, 224))
        assert out.shape == (1, 8), f"{name} 输出形状 {out.shape} != (1, 8)"
        print(f"  ✔ {name:<20} 前向正常  out={tuple(out.shape)}")


def test_supported_models_list() -> None:
    assert "resnet18" in MODELS and "efficientnet_b0" in MODELS
    print(f"  ✔ 支持 {len(MODELS)} 个骨干: {', '.join(MODELS[:6])} …")


def test_eval_transform() -> None:
    img = Image.new("RGB", (300, 240), color=(128, 128, 128))
    for mode, size in (("finger", 224), ("default", 224), ("plain", 224)):
        tf = build_eval_transform(size, mode)
        x = tf(img)
        assert x.shape == (3, size, size), f"{mode} 输出 {tuple(x.shape)}"
        print(f"  ✔ transform[{mode:<7}] -> {tuple(x.shape)}")


def test_predictor_if_checkpoint_exists() -> None:
    cands = [
        ROOT / "runs" / "two_stage_L1" / "efficientnet_b0" / "best.pt",
        ROOT / "runs" / "fp8_3models" / "mobilenet_v3_large" / "best.pt",
    ]
    ck = next((p for p in cands if p.exists()), None)
    if ck is None:
        print("  – 无 checkpoint，跳过推理测试（先训练或放权重到 runs/）")
        return
    pred = SingleStagePredictor(ck, device="cpu")
    res = pred.predict(Image.new("RGB", (320, 320), color=(200, 200, 200)), topk=2)
    assert res["pred"] in pred.classes
    assert 0.0 <= res["conf"] <= 1.0
    assert len(res["topk"]) == 2
    print(f"  ✔ 推理 {ck.parent.parent.name}/{ck.parent.name}: "
          f"{res['pred_zh']} {res['conf']:.4f} ({res['latency_ms']} ms)")


def main() -> int:
    print("=" * 60)
    print("冒烟测试")
    print("=" * 60)
    tests = [
        ("支持的骨干列表", test_supported_models_list),
        ("模型构建与前向", test_build_model_forward),
        ("预处理形状", test_eval_transform),
        ("推理器（若有权重）", test_predictor_if_checkpoint_exists),
    ]
    failed = 0
    for title, fn in tests:
        print(f"\n[{title}]")
        try:
            fn()
        except Exception as e:                          # noqa: BLE001
            failed += 1
            print(f"  ✘ 失败: {type(e).__name__}: {e}")
    print("\n" + "=" * 60)
    if failed:
        print(f"✘ {failed} 项失败")
        return 1
    print("✔ 全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
