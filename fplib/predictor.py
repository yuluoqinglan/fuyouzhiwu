# -*- coding: utf-8 -*-
"""fplib —— 指纹活体检测的共享推理库。

模块划分：
    predictor.SingleStagePredictor  单模型推理器（扁平 8 类 / 单级二分类均可）
    predictor.CascadePredictor      两级级联推理器（L1 判真假 → L2 判材料）

设计原则（与论文第 5 章一致）：
    1. 预处理**必须**与训练时一致，否则精度会静默下降。训练脚本会把 aug_mode
       写进 checkpoint，推理时优先读取它；老 checkpoint 缺该字段时按 "finger"
       处理（本项目的全部模型都是用 --aug-mode finger 训练的）。
    2. 类别顺序**只**从 checkpoint 的 classes 字段读取，绝不依赖目录字母序，
       避免 ImageFolder 排序与训练时不一致这种最隐蔽的事故。
    3. 推理全程 torch.inference_mode()，并支持 CPU / CUDA 自动切换。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from train_cls import IMAGENET_MEAN, IMAGENET_STD, build_model  # noqa: E402

__all__ = [
    "CLASS_ZH",
    "SingleStagePredictor",
    "CascadePredictor",
    "resolve_device",
    "build_eval_transform",
]

# 类别英文名 → 中文展示名（缺失时回落英文原值）
CLASS_ZH: dict[str, str] = {
    # 扁平 8 类
    "Live_真人活体": "真人活体",
    "Latex_乳胶": "乳胶（伪造）",
    "Gelatin_明胶": "明胶（伪造）",
    "WoodGlue_木胶": "木胶（伪造）",
    "Playdoh_橡皮泥": "橡皮泥（伪造）",
    "BodyDouble_高仿翻模": "高仿翻模（伪造）",
    "EcoFlex_硅橡胶": "硅橡胶（伪造）",
    "Modasil_改性硅胶": "改性硅胶（伪造）",
    # 两级：第一级
    "1_Real": "真人活体",
    "2_Fake": "伪造指模",
    # 两级：第二级材料（与上面同名，复用）
}

# 不做随机裁剪的增强模式 —— 评估时用 Resize((s, s)) 直接压成正方形
_NO_CROP_MODES = {"finger", "plain", "ecg"}


def resolve_device(prefer: str | None = None) -> torch.device:
    """选择推理设备。prefer 可为 'cuda' / 'cpu' / None（自动）。"""
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("指定了 --device cuda，但当前环境 CUDA 不可用")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_eval_transform(imgsz: int, aug_mode: str = "finger"):
    """构造与训练一致的评估预处理。

    必须与 scripts/train_cls.py 的 eval_tf 完全对应：
        aug_mode in {finger, plain, ecg} -> Resize((s, s))          # 不裁剪
        其它（default）                  -> Resize(s*1.14) + CenterCrop(s)
    """
    from torchvision import transforms

    if aug_mode in _NO_CROP_MODES:
        spatial = [transforms.Resize((imgsz, imgsz))]
    else:
        spatial = [transforms.Resize(int(imgsz * 1.14)), transforms.CenterCrop(imgsz)]
    return transforms.Compose(
        spatial
        + [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class SingleStagePredictor:
    """加载单个 checkpoint，提供 predict(PIL.Image) -> dict。"""

    def __init__(
        self,
        weights: str | Path,
        device: str | torch.device | None = None,
        aug_mode: str | None = None,
        max_side: int = 1600,
    ):
        self.weights = Path(weights)
        if not self.weights.exists():
            raise FileNotFoundError(f"权重文件不存在: {self.weights}")

        ck = torch.load(str(self.weights), map_location="cpu", weights_only=False)
        if not isinstance(ck, dict):
            raise RuntimeError(f"{self.weights} 不是本项目保存的 checkpoint 格式")

        self.classes: list[str] = list(ck.get("classes") or [])
        if not self.classes:
            raise RuntimeError(f"{self.weights} 缺少 classes 字段，无法确定类别顺序")

        self.model_name: str = ck.get("model") or "resnet18"
        self.imgsz: int = int(ck.get("imgsz") or 224)
        # checkpoint 里的 aug_mode 优先；老权重没有该字段时按 finger 处理
        self.aug_mode: str = aug_mode or ck.get("aug_mode") or "finger"
        self.val_top1: float | None = ck.get("val_top1")
        self.epoch: int | None = ck.get("epoch")

        self.device = (
            device if isinstance(device, torch.device) else resolve_device(device)
        )
        self.model = build_model(self.model_name, len(self.classes), pretrained=False)
        missing, unexpected = self.model.load_state_dict(ck["state_dict"], strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"权重与网络结构不匹配: missing={len(missing)}, unexpected={len(unexpected)}"
            )
        self.model.to(self.device).eval()

        self.tf = build_eval_transform(self.imgsz, self.aug_mode)
        self.max_side = max_side
        self.n_params_m = round(sum(p.numel() for p in self.model.parameters()) / 1e6, 2)
        self._cam = None          # 懒加载：只有请 Grad-CAM 时才建钩子

        # 预热一次：首次前向含 cuDNN 自动调优，避免第一个请求异常慢
        with torch.inference_mode():
            self.model(torch.zeros(1, 3, self.imgsz, self.imgsz, device=self.device))

    # ------------------------------------------------------------------ 工具
    def _preprocess(self, img: Image.Image) -> torch.Tensor:
        img = img.convert("RGB")
        if self.max_side and max(img.size) > self.max_side:
            scale = self.max_side / max(img.size)
            img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))))
        return self.tf(img).unsqueeze(0).to(self.device)

    def probabilities(self, img: Image.Image) -> torch.Tensor:
        """返回形状 [C] 的 softmax 概率。"""
        x = self._preprocess(img)
        with torch.inference_mode():
            logits = self.model(x)
            return torch.softmax(logits, dim=1)[0]

    # ------------------------------------------------------------------ 预测
    def predict(self, img: Image.Image, topk: int = 3) -> dict[str, Any]:
        t0 = time.time()
        probs = self.probabilities(img)
        k = max(1, min(topk, len(self.classes)))
        confs, idxs = probs.topk(k)

        top = [
            {
                "label": self.classes[int(i)],
                "name_zh": CLASS_ZH.get(self.classes[int(i)], self.classes[int(i)]),
                "prob": round(float(c), 4),
            }
            for c, i in zip(confs, idxs)
        ]
        return {
            "pred": top[0]["label"],
            "pred_zh": top[0]["name_zh"],
            "conf": top[0]["prob"],
            "topk": top,
            "latency_ms": round((time.time() - t0) * 1000, 1),
            "model": self.model_name,
            "imgsz": self.imgsz,
            "aug_mode": self.aug_mode,
        }

    def info(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "params_m": self.n_params_m,
            "classes": self.classes,
            "imgsz": self.imgsz,
            "aug_mode": self.aug_mode,
            "device": str(self.device),
            "weights": str(self.weights),
            "val_top1": self.val_top1,
            "epoch": self.epoch,
        }

    # -------------------------------------------------------------- Grad-CAM
    def gradcam(self, img: Image.Image, class_idx: int | None = None,
                size: int = 320) -> dict[str, Any]:
        """对指定类别做 Grad-CAM，返回可直接给前端的三张图（data URI）。

        class_idx 为空时取概率最高的类别。
        """
        if self._cam is None:
            from .gradcam import GradCAM
            self._cam = GradCAM(self.model, self.model_name)

        x = self._preprocess(img)
        if class_idx is None:
            probs = self.probabilities(img)
            class_idx = int(probs.argmax().item())
        cam = self._cam.compute(x, int(class_idx))

        from .gradcam import build_payload
        label = self.classes[int(class_idx)] if 0 <= int(class_idx) < len(self.classes) else "?"
        payload = build_payload(img, cam, CLASS_ZH.get(label, label), size=size)
        payload["class"] = label
        payload["class_idx"] = int(class_idx)
        return payload


class CascadePredictor:
    """两级级联：L1 判真人/伪造，若判为伪造再交给 L2 判材料。

    这是论文采用的主方案。相比扁平 8 类：
        + 直接给出活体检测必需的 FAR / FRR 口径
        + 决策可解释（先判真假，再判材料）
        - 端到端准确率略低（误差逐级累积，实测 −0.53 点）
    """

    def __init__(
        self,
        l1_weights: str | Path,
        l2_weights: str | Path,
        device: str | torch.device | None = None,
        aug_mode: str | None = None,
        live_threshold: float = 0.5,
    ):
        self.l1 = SingleStagePredictor(l1_weights, device=device, aug_mode=aug_mode)
        self.l2 = SingleStagePredictor(l2_weights, device=device, aug_mode=aug_mode)
        self.live_threshold = float(live_threshold)
        # 在第一级类别里定位 Real / Fake 的下标（类别名可能带 1_ / 2_ 前缀）
        self.real_idx = self._find(self.l1.classes, ("real", "live", "真人", "活体"))
        self.fake_idx = self._find(self.l1.classes, ("fake", "spoof", "伪造", "假"))
        if self.real_idx is None or self.fake_idx is None:
            raise RuntimeError(f"第一级类别无法识别真/假: {self.l1.classes}")

    @staticmethod
    def _find(classes: list[str], keys: tuple[str, ...]) -> int | None:
        for i, c in enumerate(classes):
            low = c.lower()
            if any(k in low for k in keys):
                return i
        return None

    def predict(
        self,
        img: Image.Image,
        topk: int = 3,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """一次级联推理。

        threshold 为空时用构造时的 live_threshold；显式传入则本次生效
        （网页上的阈值滑块借此实现「不重启服务即可调整安全策略」）。
        """
        t0 = time.time()
        thr = float(self.live_threshold if threshold is None else threshold)

        p1 = self.l1.probabilities(img)
        p_real = float(p1[self.real_idx])
        p_fake = float(p1[self.fake_idx])
        is_live = p_real >= thr

        result: dict[str, Any] = {
            "is_live": is_live,
            "stage1": {
                "label": "真人活体" if is_live else "伪造指模",
                "p_real": round(p_real, 4),
                "p_fake": round(p_fake, 4),
                "threshold": round(thr, 4),
            },
        }

        if is_live:
            label = self.l1.classes[self.real_idx]
            result.update(
                pred=label,
                pred_zh="真人活体",
                conf=round(p_real, 4),
                topk=[{"label": label, "name_zh": "真人活体", "prob": round(p_real, 4)}],
                materials=[],
            )
        else:
            p2 = self.l2.probabilities(img)
            k = max(1, min(topk, len(self.l2.classes)))
            confs, idxs = p2.topk(k)
            materials = [
                {
                    "label": self.l2.classes[int(i)],
                    "name_zh": CLASS_ZH.get(self.l2.classes[int(i)], self.l2.classes[int(i)]),
                    "prob": round(float(c), 4),
                }
                for c, i in zip(confs, idxs)
            ]
            result.update(
                pred=materials[0]["label"],
                pred_zh=materials[0]["name_zh"],
                conf=materials[0]["prob"],
                topk=materials,
                materials=materials,
            )

        result["latency_ms"] = round((time.time() - t0) * 1000, 1)
        result["mode"] = "cascade"
        return result

    def info(self) -> dict[str, Any]:
        return {
            "mode": "cascade",
            "device": str(self.l1.device),
            "live_threshold": self.live_threshold,
            "stage1": self.l1.info(),
            "stage2": self.l2.info(),
        }

    # -------------------------------------------------------------- Grad-CAM
    def gradcam(self, img: Image.Image, threshold: float | None = None,
                size: int = 320) -> dict[str, Any]:
        """两级各自的 Grad-CAM。

        - 第一级：按本次阈值判定真/假，对**判定的那一类**做热力图；
        - 第二级：仅当判为伪造时，对 L2 预测出的材料类别做热力图。

        这样前端展示的两张图，正好对应“为什么判它是假”和“为什么是这种材料”。
        """
        thr = float(self.live_threshold if threshold is None else threshold)
        p1 = self.l1.probabilities(img)
        p_real = float(p1[self.real_idx])
        is_live = p_real >= thr

        cam1 = self.l1.gradcam(img, self.real_idx if is_live else self.fake_idx, size=size)
        out: dict[str, Any] = {
            "available": True,
            "liveness": cam1,
            "material": None,
        }
        if not is_live:
            p2 = self.l2.probabilities(img)
            idx2 = int(p2.argmax().item())
            out["material"] = self.l2.gradcam(img, idx2, size=size)
        return out
