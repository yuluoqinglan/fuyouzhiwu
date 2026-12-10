#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""app.py —— 指纹活体检测与伪造材料识别系统（Flask Web 服务）

毕业设计「系统实现」部分的完整实现，技术栈：**Flask + Jinja2 + SQLite + PyTorch**。

为什么用 Flask（对应任务书 4）系统开发 / 系统实现模块）：
    1. 任务书明确要求「使用 Flask 搭建 Web 检测系统」，Flask 轻量、路由直观，
       适合答辩现场讲清「一个请求是怎么变成一次判定的」；
    2. 系统只需要 4 个页面 + 一组 JSON 接口，不需要异步/依赖注入；
    3. 与 PyTorch 同进程部署，模型加载一次常驻，单张推理 ~12 ms。

页面:
    /            检测页（单张 / 批量上传、阈值调节、Grad-CAM 可视化）
    /history     历史记录（分页、按结论筛选、导出 CSV、删除）
    /model       模型与指标（权重信息、测试集指标、混淆矩阵等图表）
    /about       系统说明（数据集、方法、技术栈）
    /docs        接口文档（答辩时可现场演示）

接口:
    POST   /api/predict            单张识别（支持 threshold 覆盖、with_cam 开关）
    POST   /api/predict/batch      批量识别
    GET    /api/records            历史记录分页查询
    DELETE /api/records/<id>       删除一条
    DELETE /api/records            清空
    GET    /api/records/export     导出 CSV
    GET    /api/stats              统计卡片
    GET    /health                 服务与模型状态
    GET    /api/metrics            测试集指标
    GET    /api/samples            示例图片列表

启动:
    python server/app.py                       # 开发模式，默认 http://127.0.0.1:8000
    flask --app server.app run --port 8000     # 或标准 Flask 方式

环境变量:
    FP_MODE             cascade（默认，两级级联）| flat（扁平 8 类单模型）
    FP_DEVICE           cuda / cpu，默认自动
    FP_LIVE_THRESHOLD   第一级活体判定阈值，默认 0.5
    FP_PORT             端口，默认 8000
    FP_CAM              Grad-CAM 总开关，默认 1

设计要点:
    1. 模型首次请求时加载并常驻显存，后续请求只做前向；
    2. 预处理严格跟随 checkpoint 里记录的 aug_mode，杜绝训练-推理不一致；
    3. 阈值可在网页端实时调整，对应「安全策略可配置」的工程需求；
    4. 每次识别落库（SQLite），支持追溯、统计与导出；
    5. Grad-CAM 与推理共用同一张输入张量，热力图即「模型做这次判定的依据」。
"""
from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
from pathlib import Path

import torch
from flask import (Flask, Response, abort, jsonify, render_template, request,
                   send_from_directory)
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
MAX_BATCH = 50
ALLOWED = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = Flask(__name__, static_folder=str(HERE / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
app.config["JSON_AS_ASCII"] = False

try:                                        # Flask >= 2.3 用 provider API
    app.json.ensure_ascii = False           # type: ignore[attr-defined]
except Exception:                           # noqa: BLE001
    app.config["JSON_AS_ASCII"] = False

_INFER_LOCK = threading.Lock()              # Grad-CAM 会临时加钩子，必须串行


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
    cam_enabled = os.environ.get("FP_CAM", "1") not in ("0", "false", "False")


state = State()
_load_lock = threading.Lock()


def ensure_loaded() -> None:
    """懒加载：第一个请求进来时才加载模型（避免 flask reloader 重复加载）。"""
    if state.predictor is not None:
        return
    with _load_lock:
        if state.predictor is not None:
            return
        db.init()
        t0 = time.time()
        state.predictor, state.mode = build_predictor()
        state.load_seconds = round(time.time() - t0, 2)


def _require():
    ensure_loaded()
    if state.predictor is None:
        abort(503, "模型尚未就绪")
    return state.predictor


# --------------------------------------------------------------------- 工具函数
def _open_image(raw: bytes) -> Image.Image:
    if not raw:
        abort(400, "空文件")
    if len(raw) > MAX_UPLOAD:
        abort(413, f"图片超过 {MAX_UPLOAD // 1024 // 1024}MB")
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception as e:                                     # noqa: BLE001
        abort(400, f"无法解析图片: {e}")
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
    (ROOT / "data" / "uploads").mkdir(parents=True, exist_ok=True)
    t.save(ROOT / "data" / "uploads" / name, "JPEG", quality=85)
    return name


def _run_one(img: Image.Image, filename: str, threshold: float | None,
             with_cam: bool = True) -> dict:
    p = _require()
    with _INFER_LOCK:
        if state.mode == "cascade" and hasattr(p, "live_threshold"):
            res = p.predict(img, threshold=threshold)
        else:
            res = p.predict(img)
            res["mode"] = "flat"

        # ---- Grad-CAM：与判定同源，回答“模型看了哪里” ----
        if with_cam and state.cam_enabled:
            try:
                if state.mode == "cascade" and hasattr(p, "gradcam"):
                    res["gradcam"] = p.gradcam(img, threshold=threshold)
                else:
                    cam = p.gradcam(img)
                    res["gradcam"] = {"available": True, "liveness": cam, "material": None}
            except Exception as e:                             # noqa: BLE001
                res["gradcam"] = {"available": False, "error": str(e)}
        else:
            res["gradcam"] = {"available": False, "reason": "disabled"}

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


def _ctx(active: str, **extra) -> dict:
    base = {"active": active, "mode": state.mode, "stats": db.stats()}
    base.update(extra)
    return base


@app.before_request
def _boot():
    ensure_loaded()


# --------------------------------------------------------------------- 页面
@app.get("/")
def page_index():
    samples_dir = ROOT / "data" / "demo"
    samples = []
    if samples_dir.exists():
        samples = [f.name for f in sorted(samples_dir.iterdir())
                   if f.suffix.lower() in ALLOWED]
    return render_template("index.html", **_ctx("index", samples=samples))


@app.get("/history")
def page_history():
    page = max(1, request.args.get("page", 1, type=int))
    label = request.args.get("label", "all")
    rows, total = db.query(page=page, size=12, label=label)
    pages = max(1, (total + 11) // 12)
    return render_template("history.html", **_ctx("history", rows=rows, total=total,
                                                  page=page, pages=pages, label=label))


@app.get("/model")
def page_model():
    p = _require()
    return render_template("model.html", **_ctx("model", info=p.info(),
                                                metrics=_load_metrics(),
                                                load_seconds=state.load_seconds))


@app.get("/about")
def page_about():
    return render_template("about.html", **_ctx("about"))


@app.get("/docs")
def page_docs():
    return render_template("docs.html", **_ctx("docs"))


# --------------------------------------------------------------------- 静态资源
@app.get("/uploads/<path:name>")
def _uploads(name: str):
    return send_from_directory(ROOT / "data" / "uploads", name)


@app.get("/demo/<path:name>")
def _demo(name: str):
    return send_from_directory(ROOT / "data" / "demo", name)


@app.get("/figures/<path:name>")
def _figures(name: str):
    return send_from_directory(ROOT / "docs" / "figures", name)


# --------------------------------------------------------------------- 接口
@app.get("/health")
def health():
    p = _require()
    info = p.info()
    if state.mode == "cascade":
        return jsonify({
            "status": "ok",
            "framework": "flask",
            "mode": "cascade",
            "model": f"{info['stage1']['model']}+{info['stage2']['model']}",
            "params_m": round(info["stage1"]["params_m"] + info["stage2"]["params_m"], 2),
            "device": info["device"],
            "classes": info["stage2"]["classes"],
            "imgsz": info["stage1"]["imgsz"],
            "aug_mode": info["stage1"]["aug_mode"],
            "live_threshold": info["live_threshold"],
            "gradcam": state.cam_enabled,
            "load_seconds": state.load_seconds,
            "weights": {"l1": info["stage1"]["weights"], "l2": info["stage2"]["weights"]},
        })
    return jsonify({
        "status": "ok",
        "framework": "flask",
        "mode": "flat",
        "model": info["model"],
        "params_m": info["params_m"],
        "device": info["device"],
        "classes": info["classes"],
        "imgsz": info["imgsz"],
        "aug_mode": info["aug_mode"],
        "gradcam": state.cam_enabled,
        "load_seconds": state.load_seconds,
        "weights": info["weights"],
    })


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
    return jsonify(_load_metrics())


@app.post("/api/predict")
def predict():
    f = request.files.get("file")
    if f is None:
        abort(400, "缺少 file 字段")
    thr = request.form.get("threshold", type=float)
    with_cam = request.form.get("with_cam", "1") not in ("0", "false", "False")
    img = _open_image(f.read())
    return jsonify(_run_one(img, f.filename or "upload", thr, with_cam=with_cam))


@app.post("/api/predict/batch")
def predict_batch():
    files = request.files.getlist("files")
    if not files:
        abort(400, "缺少 files 字段")
    if len(files) > MAX_BATCH:
        abort(400, f"单次最多 {MAX_BATCH} 张")
    thr = request.form.get("threshold", type=float)
    results, errors = [], []
    t0 = time.time()
    for f in files:
        try:
            img = _open_image(f.read())
            results.append(_run_one(img, f.filename or "upload", thr, with_cam=False))
        except Exception as e:                                 # noqa: BLE001
            errors.append({"filename": f.filename, "error": str(e)})
    live = sum(1 for r in results if r["is_live"])
    return jsonify({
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
    })


@app.get("/api/records")
def api_records():
    page = request.args.get("page", 1, type=int)
    size = request.args.get("size", 20, type=int)
    label = request.args.get("label", "all")
    rows, total = db.query(page=page, size=size, label=label)
    return jsonify({"rows": rows, "total": total, "page": page})


@app.delete("/api/records/<int:record_id>")
def api_record_delete(record_id: int):
    return jsonify({"ok": db.delete(record_id)})


@app.delete("/api/records")
def api_records_clear():
    return jsonify({"ok": True, "deleted": db.clear()})


@app.get("/api/records/export")
def api_records_export():
    data = db.export_csv(label=request.args.get("label", "all"))
    return Response(
        data,
        mimetype="text/csv",
        headers={"Content-Disposition": 'attachment; filename="records.csv"'},
    )


@app.get("/api/stats")
def api_stats():
    return jsonify(db.stats())


@app.get("/api/samples")
def api_samples():
    d = ROOT / "data" / "demo"
    if not d.exists():
        return jsonify({"available": False, "files": []})
    files = sorted(f.name for f in d.iterdir() if f.suffix.lower() in ALLOWED)
    return jsonify({"available": bool(files), "files": files})


@app.get("/api/sample/<path:name>")
def api_sample(name: str):
    d = (ROOT / "data" / "demo").resolve()
    f = (d / name).resolve()
    if d not in f.parents or not f.exists():
        abort(404, "样例不存在")
    return send_from_directory(d, name)


# --------------------------------------------------------------------- 错误
@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(413)
@app.errorhandler(503)
def _http_error(e):                                            # noqa: ANN001
    code = getattr(e, "code", 500)
    msg = getattr(e, "description", str(e))
    if request.path.startswith("/api/"):
        return jsonify({"error": msg, "code": code}), code
    return render_template("error.html", **_ctx("error", code=code, message=msg)), code


def _lan_ip() -> str:
    """取本机在局域网里的 IPv4（给同事/老师访问用）。

    注意：开了代理/VPN 时默认路由会指向虚拟网卡（如 198.18.x.x），
    那种地址别人访问不到，所以要挑真正的私有网段。
    """
    import socket

    cands: list[str] = []
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))          # 只用来选路由，不会真的发包
        cands.append(s.getsockname()[0])
    except OSError:
        pass
    finally:
        s.close()

    try:
        cands.extend(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass

    def score(ip: str) -> int:
        if ip.startswith("192.168."):
            return 4
        if ip.startswith("10."):
            return 3
        if any(ip.startswith(f"172.{i}.") for i in range(16, 32)):
            return 2
        return 1

    def usable(ip: str) -> bool:
        return not (ip.startswith("127.") or ip.startswith("169.254.")
                    or ip.startswith("198.18.") or ip.startswith("198.19.")
                    or ip.endswith(".255"))

    valid = [ip for ip in dict.fromkeys(cands) if usable(ip)]
    return max(valid, key=score) if valid else "127.0.0.1"


if __name__ == "__main__":
    ensure_loaded()
    host = os.environ.get("FP_HOST", "127.0.0.1")
    port = int(os.environ.get("FP_PORT", "8000"))
    if host == "0.0.0.0":
        print(f"\n  本机打开      http://127.0.0.1:{port}")
        print(f"  局域网内他人  http://{_lan_ip()}:{port}")
        print("  （需放行防火墙端口；仅同一 WiFi/网线内可用）\n")
    app.run(host=host, port=port, debug=False, threaded=True)
