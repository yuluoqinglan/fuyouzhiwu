#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""app.py —— 指纹活体检测推理服务（FastAPI）

把训练好的权重封装成 HTTP 服务：网页上传界面 + JSON 接口。
这是毕业设计「系统实现」部分的最小可用版本（MVP）。

启动:
    python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
    # 或直接
    python server/app.py

打开浏览器: http://127.0.0.1:8000   接口文档: http://127.0.0.1:8000/docs

接口:
    GET  /                网页上传界面
    GET  /health          健康检查（模型、类别、设备、预处理）
    GET  /api/metrics     测试集指标（读取 eval/*.json）
    POST /api/predict     上传图片 → 返回活体判断 + 伪造材料 + 置信度

两种运行模式（环境变量 FP_MODE 切换，默认 cascade）:
    cascade  两级级联：L1 判真人/伪造 → 伪造再走 L2 判材料（论文主方案）
    flat     单个 8 类模型直接分类

设计要点:
    1. 模型只在启动时加载一次，常驻显存，避免每次请求重复加载；
    2. 预处理与训练/评估严格一致（预处理模式从 checkpoint 的 aug_mode 读取），
       避免「训练-推理不一致」这个最隐蔽的线上事故；
    3. 推理在 torch.inference_mode() 下执行，关闭梯度以降低显存与耗时；
    4. 类别顺序只信 checkpoint 的 classes 字段，杜绝 ImageFolder 字母序错配。
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fplib import CascadePredictor, SingleStagePredictor  # noqa: E402

HERE = Path(__file__).resolve().parent
WEIGHTS_DIR = HERE / "weights"                     # 可选：把权重放这里则优先使用
L1_DEFAULT = ROOT / "runs" / "two_stage_L1" / "efficientnet_b0" / "best.pt"
L2_DEFAULT = ROOT / "runs" / "two_stage_L2" / "efficientnet_b0" / "best.pt"
FLAT_DEFAULT = ROOT / "runs" / "fp8_3models" / "mobilenet_v3_large" / "best.pt"

MAX_UPLOAD = 10 * 1024 * 1024                      # 10 MB
MAX_SIDE = 1600                                    # 超大图先缩小，防止解码吃内存


def _pick(paths: list[Path]) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def build_predictor() -> tuple[object, str]:
    """按环境变量选择模式与权重，返回 (predictor, mode)。"""
    mode = os.environ.get("FP_MODE", "cascade").lower()
    device = os.environ.get("FP_DEVICE") or None
    threshold = float(os.environ.get("FP_LIVE_THRESHOLD", "0.5"))

    l1 = _pick([WEIGHTS_DIR / "l1_best.pt", L1_DEFAULT])
    l2 = _pick([WEIGHTS_DIR / "l2_best.pt", L2_DEFAULT])
    flat = _pick([WEIGHTS_DIR / "best.pt", FLAT_DEFAULT])

    if mode != "flat" and l1 and l2:
        return (
            CascadePredictor(l1, l2, device=device, live_threshold=threshold),
            "cascade",
        )
    if flat:
        return SingleStagePredictor(flat, device=device), "flat"
    if l1 and l2:
        return (
            CascadePredictor(l1, l2, device=device, live_threshold=threshold),
            "cascade",
        )
    raise RuntimeError(
        "找不到任何可用权重。请先训练，或把 best.pt 放到 server/weights/ 下。\n"
        f"  期望之一: {L1_DEFAULT} / {FLAT_DEFAULT}"
    )


class State:
    predictor = None
    mode = ""
    load_seconds = 0.0


state = State()
app = FastAPI(
    title="指纹活体检测系统",
    description="基于深度学习的指纹活体检测与伪造材料识别（LivDet2013）",
    version="1.0.0",
)


@app.on_event("startup")
def _load() -> None:
    t0 = time.time()
    state.predictor, state.mode = build_predictor()
    state.load_seconds = round(time.time() - t0, 2)


def _require():
    if state.predictor is None:
        raise HTTPException(503, "模型尚未就绪")
    return state.predictor


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/health")
def health():
    p = _require()
    info = p.info()
    if state.mode == "cascade":
        return {
            "status": "ok",
            "mode": "cascade",
            "model": f"{info['stage1']['model']}+{info['stage2']['model']}",
            "params_m": round(info["stage1"]["params_m"] + info["stage2"]["params_m"], 2),
            "device": info["device"],
            "classes": info["stage2"]["classes"],
            "imgsz": info["stage1"]["imgsz"],
            "aug_mode": info["stage1"]["aug_mode"],
            "live_threshold": info["live_threshold"],
            "load_seconds": state.load_seconds,
            "weights": {"l1": info["stage1"]["weights"], "l2": info["stage2"]["weights"]},
        }
    return {
        "status": "ok",
        "mode": "flat",
        "model": info["model"],
        "params_m": info["params_m"],
        "device": info["device"],
        "classes": info["classes"],
        "imgsz": info["imgsz"],
        "aug_mode": info["aug_mode"],
        "load_seconds": state.load_seconds,
        "weights": info["weights"],
    }


@app.get("/api/metrics")
def metrics():
    """读取对应模型的测试集指标，供前端展示（没有就返回 available=false）。"""
    p = _require()
    info = p.info()
    if state.mode == "cascade":
        base = Path(info["stage1"]["weights"]).parent.parent
        files = [base / "eval" / "test_comparison.csv"]
        jsons = sorted(base.glob("eval/*_test_metrics.json"))
        for f in jsons:
            if Path(info["stage1"]["weights"]).parent.name in f.name:
                files.insert(0, f)
        out = {}
        for f in files:
            if f.exists() and f.suffix == ".json":
                out["stage1"] = json.loads(f.read_text(encoding="utf-8"))
        ev = ROOT / "runs" / "two_stage_eval" / "cascade_metrics.json"
        if ev.exists():
            out["cascade"] = json.loads(ev.read_text(encoding="utf-8"))
        return {"available": bool(out), **out}

    w = Path(info["weights"])
    f = w.parent.parent / "eval" / f"{w.parent.name}_test_metrics.json"
    if not f.exists():
        return {"available": False}
    return {"available": True, "metrics": json.loads(f.read_text(encoding="utf-8"))}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    p = _require()
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "空文件")
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, f"图片超过 {MAX_UPLOAD // 1024 // 1024}MB")
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception as e:                             # noqa: BLE001
        raise HTTPException(400, f"无法解析图片: {e}") from e

    if max(img.size) > MAX_SIDE:
        scale = MAX_SIDE / max(img.size)
        img = img.resize((int(img.width * scale), int(img.height * scale)))

    res = p.predict(img)
    res["filename"] = file.filename
    res["size"] = list(img.size)
    return JSONResponse(res)


@app.get("/api/samples")
def samples():
    """列出 demo 图片（若存在），方便网页上一键试用。"""
    d = ROOT / "data" / "demo"
    if not d.exists():
        return {"available": False, "files": []}
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = sorted(f.name for f in d.iterdir() if f.suffix.lower() in exts)
    return {"available": bool(files), "files": files}


@app.get("/api/sample/{name}")
def sample_file(name: str):
    d = (ROOT / "data" / "demo").resolve()
    f = (d / name).resolve()
    if d not in f.parents or not f.exists():
        raise HTTPException(404, "样例不存在")
    return FileResponse(f)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
