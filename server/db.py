#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""db.py —— 识别记录存储（SQLite，标准库，无需额外依赖）

设计说明：
    毕业设计的演示系统需要「历史记录」来体现系统的完整性（可追溯、可导出、
    可统计），但又不希望引入 MySQL/PostgreSQL 这类需要单独部署的重量级组件，
    因此选用 Python 标准库自带的 sqlite3 —— 单文件、零配置、随项目一起拷贝即可。

    表结构 records 一条记录对应一次识别请求；缩略图单独存文件（data/uploads/），
    数据库只存文件名，避免把二进制塞进 DB 导致文件膨胀。
"""
from __future__ import annotations

import csv
import io
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB_PATH = HERE.parent / "data" / "records.db"
UPLOAD_DIR = HERE.parent / "data" / "uploads"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT    NOT NULL,
    filename    TEXT,
    thumb       TEXT,
    mode        TEXT,
    is_live     INTEGER NOT NULL,
    pred        TEXT,
    pred_zh     TEXT,
    conf        REAL,
    p_real      REAL,
    latency_ms  REAL,
    width       INTEGER,
    height      INTEGER
);
CREATE INDEX IF NOT EXISTS idx_records_ts ON records(ts DESC);
CREATE INDEX IF NOT EXISTS idx_records_live ON records(is_live);
"""

_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init() -> None:
    """建库建表（幂等）。"""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with _lock, _connect() as conn:
        conn.executescript(_SCHEMA)


def add(record: dict) -> int:
    """写入一条识别记录，返回自增 id。"""
    fields = ("ts", "filename", "thumb", "mode", "is_live", "pred", "pred_zh",
              "conf", "p_real", "latency_ms", "width", "height")
    values = [record.get(k) for k in fields]
    if not record.get("ts"):
        values[0] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sql = f"INSERT INTO records ({','.join(fields)}) VALUES ({','.join('?' * len(fields))})"
    with _lock, _connect() as conn:
        cur = conn.execute(sql, values)
        return int(cur.lastrowid)


def query(page: int = 1, size: int = 20, label: str = "all") -> tuple[list[dict], int]:
    """分页查询。label: all | live | fake。返回 (记录列表, 总数)。"""
    page = max(1, int(page))
    size = max(1, min(200, int(size)))
    where, params = "", []
    if label == "live":
        where, params = "WHERE is_live = 1", []
    elif label == "fake":
        where, params = "WHERE is_live = 0", []
    with _lock, _connect() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM records {where}", params).fetchone()[0]
        rows = conn.execute(
            f"SELECT * FROM records {where} ORDER BY id DESC LIMIT ? OFFSET ?",
            [*params, size, (page - 1) * size],
        ).fetchall()
    return [dict(r) for r in rows], int(total)


def stats() -> dict:
    """统计信息：总记录数、真人数、伪造数、平均耗时、今日数量。"""
    today = datetime.now().strftime("%Y-%m-%d") + "%"
    with _lock, _connect() as conn:
        total = conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
        live = conn.execute("SELECT COUNT(*) FROM records WHERE is_live=1").fetchone()[0]
        today_n = conn.execute(
            "SELECT COUNT(*) FROM records WHERE ts LIKE ?", (today,)
        ).fetchone()[0]
        avg = conn.execute("SELECT AVG(latency_ms) FROM records").fetchone()[0]
    return {
        "total": int(total),
        "live": int(live),
        "fake": int(total) - int(live),
        "avg_latency_ms": round(float(avg), 1) if avg else 0.0,
        "today": int(today_n),
    }


def delete(record_id: int) -> bool:
    """删除一条记录（连同缩略图文件）。"""
    with _lock, _connect() as conn:
        row = conn.execute("SELECT thumb FROM records WHERE id=?", (record_id,)).fetchone()
        if row is None:
            return False
        if row["thumb"]:
            f = UPLOAD_DIR / row["thumb"]
            if f.exists():
                f.unlink(missing_ok=True)
        conn.execute("DELETE FROM records WHERE id=?", (record_id,))
    return True


def clear() -> int:
    """清空全部记录与缩略图，返回删除条数。"""
    with _lock, _connect() as conn:
        n = conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
        conn.execute("DELETE FROM records")
    for f in UPLOAD_DIR.glob("*.jpg"):
        f.unlink(missing_ok=True)
    return int(n)


def export_csv(label: str = "all") -> bytes:
    """导出 CSV（UTF-8 BOM，Excel 直接打开不乱码）。"""
    rows, _ = query(page=1, size=100000, label=label)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["编号", "时间", "文件名", "结论", "判定类别", "置信度",
                     "p(真人)", "耗时(ms)", "模式"])
    for r in rows:
        writer.writerow([
            r["id"], r["ts"], r["filename"],
            "真人活体" if r["is_live"] else "伪造指模",
            r["pred_zh"], f"{r['conf']:.4f}",
            f"{r['p_real']:.4f}" if r["p_real"] is not None else "",
            f"{r['latency_ms']:.1f}", r["mode"],
        ])
    return ("\ufeff" + buf.getvalue()).encode("utf-8")
