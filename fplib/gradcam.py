# -*- coding: utf-8 -*-
"""gradcam.py —— 指纹活体检测的 Grad-CAM 可解释性模块。

任务书要求「系统实现模块……并给出 Grad-CAM 可视化」，论文图纸清单第 7 张
亦为「Grad-CAM 关注区域可视化」，故单独成模块，供 Web 系统与出图脚本共用。

原理（Selvaraju et al., ICCV 2017）：
    1. 取网络最后一个卷积层的特征图 A（形状 C×h×w）；
    2. 对目标类别的得分 y^c 求 ∂y^c/∂A，在空间维度取平均得到每个通道的权重 α_k；
    3. 加权求和并 ReLU：L = ReLU(Σ_k α_k·A_k)；
    4. 归一化到 [0,1] 后双线性上采样回输入尺寸。

对指纹这类“纹路 + 表面反光”判据，Grad-CAM 通常聚焦在
    · 伪造：边缘的模具压痕、气泡、反光高光、纹路断裂处；
    · 真人：连续汗孔与均匀灰度背景。
这正是答辩时解释“模型到底看了哪里”的关键证据。

依赖仅 numpy + PIL + torch，不引入 matplotlib（服务端启动快）。
"""

from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

__all__ = ["GradCAM", "jet_colormap", "render_panel", "to_data_uri"]


# --------------------------------------------------------------------- 目标层
def _pick_target_layer(model: torch.nn.Module, model_name: str) -> torch.nn.Module:
    """挑出最后一个卷积层（不同骨干的层名不一样）。"""
    name = (model_name or "").lower()
    if name.startswith("resnet"):
        return model.layer4[-1]
    if name.startswith(("efficientnet", "mobilenet_v3", "vgg")):
        return model.features[-1]
    if name.startswith("densenet"):
        return model.features[-1]
    # 兜底：找最后一个含参数的卷积层
    last = None
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            last = m
    if last is None:
        raise RuntimeError(f"无法为 {model_name} 定位卷积层，Grad-CAM 不可用")
    return last


class GradCAM:
    """对已加载的模型做 Grad-CAM。线程内复用同一个实例即可。"""

    def __init__(self, model: torch.nn.Module, model_name: str):
        self.model = model
        self.model_name = model_name
        self.layer = _pick_target_layer(model, model_name)

    # ------------------------------------------------------------ 核心计算
    def compute(self, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        """x: [1,3,H,W] 已归一化的输入张量；返回 [H,W] 的 float32，值域 [0,1]。"""
        self.model.eval()
        buf: dict[str, torch.Tensor] = {}

        def _hook(_m, _i, out):                       # noqa: ANN001
            buf["feat"] = out

        handle = self.layer.register_forward_hook(_hook)
        try:
            with torch.enable_grad():
                logits = self.model(x)
                if class_idx is None:
                    class_idx = int(logits.argmax(dim=1).item())
                score = logits[0, int(class_idx)]
                grads, = torch.autograd.grad(score, buf["feat"],
                                             retain_graph=False, create_graph=False)
        finally:
            handle.remove()

        feat = buf["feat"].detach()                    # C×h×w
        weight = grads.mean(dim=(2, 3), keepdim=True)  # C×1×1
        cam = torch.relu((weight * feat).sum(dim=1, keepdim=True))[0]  # 1×h×w
        cam = F.interpolate(cam.unsqueeze(0), size=x.shape[-2:],
                            mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().float().cpu().numpy()
        lo, hi = float(cam.min()), float(cam.max())
        return (cam - lo) / (hi - lo + 1e-8)


# --------------------------------------------------------------------- 伪彩
_JET_STOPS = np.array([
    [0.00, 0, 0, 140],
    [0.25, 0, 160, 255],
    [0.50, 0, 230, 170],
    [0.72, 255, 235, 0],
    [1.00, 235, 30, 20],
], dtype=np.float32)


def jet_colormap(cam: np.ndarray) -> np.ndarray:
    """[0,1] 的二维数组 → H×W×3 uint8 的 jet 伪彩。"""
    v = np.clip(cam, 0.0, 1.0).astype(np.float32)
    xs = _JET_STOPS[:, 0]
    return np.stack([np.interp(v, xs, _JET_STOPS[:, c]) for c in (1, 2, 3)],
                    axis=-1).round().astype(np.uint8)


# --------------------------------------------------------------------- 出图
def _to_gray_rgb(img: Image.Image, size: int) -> Image.Image:
    return img.convert("L").resize((size, size), Image.BILINEAR).convert("RGB")


def render_panel(img: Image.Image, cam: np.ndarray, size: int = 320,
                 alpha: float = 0.45) -> dict[str, Image.Image]:
    """生成三张图：原图（灰度）/ 热力图 / 叠加图。"""
    base = _to_gray_rgb(img, size)
    heat = Image.fromarray(jet_colormap(cam)).resize((size, size), Image.BILINEAR)
    over = Image.blend(base, heat, alpha=alpha)
    return {"gray": base, "heat": heat, "overlay": over}


def to_data_uri(im: Image.Image, quality: int = 90) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True, quality=quality)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_payload(img: Image.Image, cam: np.ndarray, label: str,
                  size: int = 320) -> dict[str, Any]:
    """打包成前端可直接用的结构（三张 data URI + 标签）。"""
    panels = render_panel(img, cam, size=size)
    return {
        "label": label,
        "gray": to_data_uri(panels["gray"]),
        "heat": to_data_uri(panels["heat"]),
        "overlay": to_data_uri(panels["overlay"]),
    }
