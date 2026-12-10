# -*- coding: utf-8 -*-
"""fplib —— 指纹活体检测共享库。

导出：
    SingleStagePredictor  单模型推理器
    CascadePredictor      两级级联推理器（论文主方案）
    GradCAM               Grad-CAM 可解释性可视化
    resolve_device        设备选择
"""

from .gradcam import GradCAM
from .predictor import (
    CLASS_ZH,
    CascadePredictor,
    SingleStagePredictor,
    build_eval_transform,
    resolve_device,
)

__all__ = [
    "CLASS_ZH",
    "CascadePredictor",
    "GradCAM",
    "SingleStagePredictor",
    "build_eval_transform",
    "resolve_device",
]
__version__ = "1.1.0"
