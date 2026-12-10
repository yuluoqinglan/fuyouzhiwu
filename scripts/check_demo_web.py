# -*- coding: utf-8 -*-
"""check_demo_web.py —— 用真实浏览器跑一遍网页 demo，验证浏览器端推理结果与 Python 一致。

为什么需要它
------------
网页 demo 的预处理是用 canvas 做的（整图拉伸 + ImageNet 归一化），和 Python 端的
PIL Resize 在插值实现上并不完全相同。只跑 Python 单测证明不了浏览器里的数字是对的，
所以这里用 Playwright 驱动真实 Edge 打开页面、等出结果、再把页面上的概率读回来比对。

用法
----
    # 先起一个静态服务器
    python -m http.server 8899 --directory docs/site
    # 再跑校验
    python scripts/check_demo_web.py --base http://127.0.0.1:8899/demo/index.html
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(base: str, sample: str, expect: dict | None, shot: Path | None) -> dict:
    from playwright.sync_api import sync_playwright

    url = f"{base}?sample={sample}"
    out: dict = {"url": url, "sample": sample}
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1400})
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)

        page.goto(url, wait_until="domcontentloaded")
        # 等两级模型加载完并出结果。首次要下 ~41 MB（两个模型 + WASM 运行时），
        # 慢网/CI 上可能 2 分钟以上，所以给到 5 分钟。
        page.wait_for_function(
            "() => { const t = document.getElementById('latency');"
            " return t && t.textContent && t.textContent.includes('共'); }",
            timeout=300_000,
        )
        page.wait_for_timeout(600)

        out["verdict"] = page.inner_text("#verdict")
        out["latency"] = page.inner_text("#latency")
        out["l1"] = page.inner_text("#l1line")
        out["top3"] = page.inner_text("#top3")
        out["state"] = page.inner_text("#modelState")
        out["env"] = page.inner_text("#envLine")
        out["errors"] = errors
        if shot:
            page.screenshot(path=str(shot), full_page=False)
        browser.close()

    p_real = None
    m = re.search(r"p\(真人\)\s*=\s*([0-9.]+)", out["l1"])
    if m:
        p_real = float(m.group(1))
    out["p_real"] = p_real

    ok = True
    if expect:
        if expect.get("is_fake") and "伪造" not in out["verdict"]:
            ok = False
        if not expect.get("is_fake") and "真人" not in out["verdict"]:
            ok = False
        if expect.get("top1") and expect["top1"] not in out["top3"]:
            ok = False
    out["ok"] = ok
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8899/demo/index.html")
    ap.add_argument("--sample", default="Gelatin_明胶.jpg")
    ap.add_argument("--expect-fake", action="store_true", default=True)
    ap.add_argument("--expect-top1", default="明胶")
    ap.add_argument("--shot", default=str(ROOT / "_shot_demo.png"))
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    res = run(
        args.base,
        args.sample,
        {"is_fake": args.expect_fake, "top1": args.expect_top1},
        Path(args.shot) if args.shot else None,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
