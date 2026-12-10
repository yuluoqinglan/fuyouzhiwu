#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""app.py —— 指纹活体检测与伪造材料识别系统（Web 服务）

毕业设计「系统实现」部分的完整实现，基于 FastAPI + Jinja2 + SQLite + PyTorch。

页面:
    /            检测页（单张 / 批量上传、阈值调节、结果可视化）
    /history     历史记录（分页、按结论筛选、导出 CSV、删除）
    /model       模型与指标（权重信息、测试集指标、混淆矩阵等图表）
    /about       系统说明（数据集、方法、技术栈）

接口:
    POST   /api/predict            单张识别（可带 threshold 覆盖默认阈值）
    POST   /api/predict/batch      批量识别
    GET    /api/records            历史记录分页查询
    DELETE /api/records/{id}       删除一条
    DELETE /api/records            清空
    GET    /api/records/export     导出 CSV
    GET    /api/stats              统计卡片
    GET    /health                 服务与模型状态
    GET    /api/metrics            测试集指标
    GET    /api/samples            示例图片列表

启动:
    python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
    # 或
    python server/app.py

环境变量:
    FP_MODE             cascade（默认，两级级联）| flat（扁平 8 类单模型）
    FP_DEVICE           cuda / cpu，默认自动
    FP_LIVE_THRESHOLD   第一级活体判定阈值，默认 0.5
    FP_PORT             端口，默认 8000

设计要点:
    1. 模型启动时加载一次常驻显存，请求内只做前向；
    2. 预处理严格跟随 checkpoint 里记录的 aug_mode，杜绝训练-推理不一致；
    3. 阈值可在网页端实时调整，对应「安全策略可配置」的工程需求；
    4. 每次识别落库（SQLite），支持追溯、统计与导出，作为系统完整性的体现。
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fplib import CascadePredictor, SingleStagePredictor  # noqa: E402
from server import db                                      # noqa: E402

HERE = Path(__file__).resolve().parent
WEIGHTS_DIR = HERE / "weights"
L1_DEFAULT = ROOT / "runs" / "two_stage_L1" / "efficientnet_b0" / "best.pt"
L2_DEFAULT = ROOT / "runs" / "two_stage_L2" / "efficientnet_b0" / "best.pt"
FLAT_DEFAULT = ROOT / "runs" / "fp8_3models" / "mobilenet_v3_large" / "best.pt"

MAX_UPLOAD = 10 * 1024 * 1024
MAX_SIDE = 1600
THUMB_SIDE = 260
ALLOWED = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# --------------------------------------------------------------------- 模型装配
def _pick(paths: list[Path]) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def build_predictor() -> tuple[object, str]:
    mode = os.environ.get("FP_MODE", "cascade").lower()
    device = os.environ.get("FP_DEVICE") or None
    threshold = float(os.environ.get("FP_LIVE_THRESHOLD", "0.5"))

    l1 = _pick([WEIGHTS_DIR / "l1_best.pt", L1_DEFAULT])
    l2 = _pick([WEIGHTS_DIR / "l2_best.pt", L2_DEFAULT])
    flat = _pick([WEIGHTS_DIR / "best.pt", FLAT_DEFAULT])

    if mode != "flat" and l1 and l2:
        return CascadePredictor(l1, l2, device=device, live_threshold=threshold), "cascade"
    if flat:
        return SingleStagePredictor(flat, device=device), "flat"
    if l1 and l2:
        return CascadePredictor(l1, l2, device=device, live_threshold=threshold), "cascade"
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
    title="指纹活体检测与伪造材料识别系统",
    description="基于深度学习的指纹活体检测与系统实现（LivDet 2013）",
    version="1.1.0",
)

app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
_uploads = ROOT / "data" / "uploads"
_uploads.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=_uploads), name="uploads")
app.mount("/figures", StaticFiles(directory=ROOT / "docs" / "figures"), name="figures")
if (ROOT / "data" / "demo").exists():
    app.mount("/demo", StaticFiles(directory=ROOT / "data" / "demo"), name="demo")

templates = Jinja2Templates(directory=str(HERE / "templates"))


@app.on_event("startup")
def _load() -> None:
    db.init()
    t0 = time.time()
    state.predictor, state.mode = build_predictor()
    state.load_seconds = round(time.time() - t0, 2)


def _require():
    if state.predictor is None:
        raise HTTPException(503, "模型尚未就绪")
    return state.predictor


# --------------------------------------------------------------------- 工具函数
def _open_image(raw: bytes) -> Image.Image:
    if not raw:
        raise HTTPException(400, "空文件")
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, f"图片超过 {MAX_UPLOAD // 1024 // 1024}MB")
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception as e:                                     # noqa: BLE001
        raise HTTPException(400, f"无法解析图片: {e}") from e
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    if max(img.size) > MAX_SIDE:
        scale = MAX_SIDE / max(img.size)
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))))
    return img


def _save_thumb(img: Image.Image) -> str:
    """存一张缩略图供历史记录页展示，返回文件名。"""
    t = img.copy()
    t.thumbnail((THUMB_SIDE, THUMB_SIDE))
    if t.mode != "RGB":
        t = t.convert("RGB")
    name = f"{int(time.time() * 1000)}_{os.urandom(3).hex()}.jpg"
    t.save(_uploads / name, "JPEG", quality=85)
    return name


def _run_one(img: Image.Image, filename: str, threshold: float | None) -> dict:
    p = _require()
    if state.mode == "cascade" and hasattr(p, "live_threshold"):
        res = p.predict(img, threshold=threshold)
    else:
        res = p.predict(img)
        res["mode"] = "flat"
    res["mode"] = state.mode
    res["filename"] = filename
    res["size"] = list(img.size)
    res["thumb"] = _save_thumb(img)
    db.add({
        "filename": filename,
        "thumb": res["thumb"],
        "mode": state.mode,
        "is_live": 1 if res["is_live"] else 0,
        "pred": res.get("pred"),
        "pred_zh": res.get("pred_zh"),
        "conf": res.get("conf"),
        "p_real": (res.get("stage1") or {}).get("p_real", res.get("conf")),
        "latency_ms": res.get("latency_ms"),
        "width": img.width,
        "height": img.height,
    })
    return res


def _ctx(request: Request, active: str, **extra) -> dict:
    base = {
        "request": request,
        "active": active,
        "mode": state.mode,
        "stats": db.stats(),
    }
    base.update(extra)
    return base


# --------------------------------------------------------------------- 页面
@app.get("/", response_class=HTMLResponse)
def page_index(request: Request):
    samples_dir = ROOT / "data" / "demo"
    samples = []
    if samples_dir.exists():
        samples = [f.name for f in sorted(samples_dir.iterdir())
                   if f.suffix.lower() in ALLOWED]
    return templates.TemplateResponse(
        request, "index.html",
        _ctx(request, "index", samples=samples),
    )


@app.get("/history", response_class=HTMLResponse)
def page_history(request: Request, page: int = 1, label: str = "all"):
    rows, total = db.query(page=page, size=12, label=label)
    pages = max(1, (total + 11) // 12)
    return templates.TemplateResponse(
        request, "history.html",
        _ctx(request, "history", rows=rows, total=total, page=page,
             pages=pages, label=label),
    )


@app.get("/model", response_class=HTMLResponse)
def page_model(request: Request):
    p = _require()
    info = p.info()
    metrics = _load_metrics()
    return templates.TemplateResponse(
        request, "model.html",
        _ctx(request, "model", info=info, metrics=metrics,
             load_seconds=state.load_seconds),
    )


@app.get("/about", response_class=HTMLResponse)
def page_about(request: Request):
    return templates.TemplateResponse(request, "about.html", _ctx(request, "about"))


# --------------------------------------------------------------------- 接口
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


def _load_metrics() -> dict:
    """汇总测试集指标 JSON，供「模型与指标」页展示。"""
    out: dict = {"available": False}
    try:
        p = _require()
        info = p.info()
        if state.mode == "cascade":
            base = Path(info["stage1"]["weights"]).parent.parent
            for key, weights in (("stage1", info["stage1"]["weights"]),
                                 ("stage2", info["stage2"]["weights"])):
                f = base.parent / Path(weights).parent.parent.name / "eval" / \
                    f"{Path(weights).parent.name}_test_metrics.json"
                if not f.exists():
                    f = Path(weights).parent.parent / "eval" / \
                        f"{Path(weights).parent.name}_test_metrics.json"
                if f.exists():
                    out[key] = json.loads(f.read_text(encoding="utf-8"))
            ev = ROOT / "runs" / "two_stage_eval" / "cascade_metrics.json"
            if ev.exists():
                out["cascade"] = json.loads(ev.read_text(encoding="utf-8"))
        else:
            w = Path(info["weights"])
            f = w.parent.parent / "eval" / f"{w.parent.name}_test_metrics.json"
            if f.exists():
                out["metrics"] = json.loads(f.read_text(encoding="utf-8"))
        flat_dir = ROOT / "runs" / "fp8_3models"
        flat = {}
        for d in sorted(flat_dir.glob("*")):
            f = flat_dir / "eval" / f"{d.name}_test_metrics.json"
            if f.exists():
                flat[d.name] = json.loads(f.read_text(encoding="utf-8"))
        if flat:
            out["flat8"] = flat
        loso = ROOT / "docs" / "metrics" / "loso_summary.json"
        if loso.exists():
            out["loso"] = json.loads(loso.read_text(encoding="utf-8"))
        out["available"] = True
    except Exception:                                          # noqa: BLE001
        pass
    return out


@app.get("/api/metrics")
def metrics():
    return _load_metrics()


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), threshold: float | None = Form(None)):
    raw = await file.read()
    img = _open_image(raw)
    res = _run_one(img, file.filename or "upload", threshold)
    return JSONResponse(res)


@app.post("/api/predict/batch")
async def predict_batch(files: list[UploadFile] = File(...),
                        threshold: float | None = Form(None)):
    if len(files) > 50:
        raise HTTPException(400, "单次最多 50 张")
    results, errors = [], []
    t0 = time.time()
    for f in files:
        try:
            img = _open_image(await f.read())
            results.append(_run_one(img, f.filename or "upload", threshold))
        except HTTPException as e:
            errors.append({"filename": f.filename, "error": e.detail})
    live = sum(1 for r in results if r["is_live"])
    return {
        "results": results,
        "errors": errors,
        "summary": {
            "count": len(results),
            "live": live,
            "fake": len(results) - live,
            "total_ms": round((time.time() - t0) * 1000, 1),
            "avg_ms": round(sum(r["latency_ms"] for r in results) / len(results), 1)
            if results else 0.0,
        },
    }


@app.get("/api/records")
def api_records(page: int = 1, size: int = 20, label: str = "all"):
    rows, total = db.query(page=page, size=size, label=label)
    return {"rows": rows, "total": total, "page": page}


@app.delete("/api/records/{record_id}")
def api_record_delete(record_id: int):
    return {"ok": db.delete(record_id)}


@app.delete("/api/records")
def api_records_clear():
    return {"ok": True, "deleted": db.clear()}


@app.get("/api/records/export")
def api_records_export(label: str = "all"):
    data = db.export_csv(label=label)
    return Response(
        content=data,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="records.csv"'},
    )


@app.get("/api/stats")
def api_stats():
    return db.stats()


@app.get("/api/samples")
def api_samples():
    d = ROOT / "data" / "demo"
    if not d.exists():
        return {"available": False, "files": []}
    files = sorted(f.name for f in d.iterdir() if f.suffix.lower() in ALLOWED)
    return {"available": bool(files), "files": files}


@app.get("/api/sample/{name}")
def api_sample(name: str):
    d = (ROOT / "data" / "demo").resolve()
    f = (d / name).resolve()
    if d not in f.parents or not f.exists():
        raise HTTPException(404, "样例不存在")
    return FileResponse(f)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("FP_PORT", "8000")),
                reload=False)
