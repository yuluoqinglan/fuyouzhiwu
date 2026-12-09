#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""predict.py —— 指纹活体检测命令行推理工具。

支持两种模式：
    cascade（默认，论文主方案）：L1 判真人/伪造 → 伪造再走 L2 判材料
    flat                     ：单个 8 类模型直接分类

用法:
    # 单张图片（级联）
    python predict.py --image data/demo/live_01.png
    python predict.py --image data/demo/fake_latex.png --json out.json

    # 整个目录（递归），输出 CSV
    python predict.py --dir data/test_samples --csv preds.csv

    # 扁平单模型
    python predict.py --weights runs/fp8_3models/mobilenet_v3_large/best.pt \
                      --image data/demo/live_01.png

    # 只用 CPU
    python predict.py --image x.png --device cpu
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from fplib import CascadePredictor, SingleStagePredictor  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

DEFAULT_L1 = ROOT / "runs" / "two_stage_L1" / "efficientnet_b0" / "best.pt"
DEFAULT_L2 = ROOT / "runs" / "two_stage_L2" / "efficientnet_b0" / "best.pt"
DEFAULT_FLAT = ROOT / "runs" / "fp8_3models" / "mobilenet_v3_large" / "best.pt"


def find_images(path: Path, recursive: bool = True) -> list[Path]:
    if path.is_file():
        return [path]
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in path.glob(pattern) if p.suffix.lower() in IMG_EXT)


def build_predictor(args):
    """按参数装配推理器。"""
    if args.weights:                                   # 扁平单模型优先
        return SingleStagePredictor(args.weights, device=args.device,
                                    aug_mode=args.aug_mode)
    l1 = Path(args.l1) if args.l1 else DEFAULT_L1
    l2 = Path(args.l2) if args.l2 else DEFAULT_L2
    if not (l1.exists() and l2.exists()):
        raise SystemExit(
            f"级联权重缺失:\n  L1={l1} ({'存在' if l1.exists() else '缺失'})\n"
            f"  L2={l2} ({'存在' if l2.exists() else '缺失'})\n"
            "请先训练，或用 --weights 指定扁平模型。"
        )
    return CascadePredictor(l1, l2, device=args.device, aug_mode=args.aug_mode,
                            live_threshold=args.live_threshold)


def fmt_verdict(res: dict) -> tuple[str, str]:
    """返回 (结论, 详情) 两段文字。"""
    if res.get("mode") == "cascade":
        s1 = res["stage1"]
        if res["is_live"]:
            return "真人活体", f"p(real)={s1['p_real']:.4f}"
        return f"伪造 → {res['pred_zh']}", (
            f"p(fake)={s1['p_fake']:.4f}, 材料置信度={res['conf']:.4f}"
        )
    return res["pred_zh"], f"置信度={res['conf']:.4f}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="指纹活体检测推理（支持级联 / 扁平）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = ap.add_argument_group("输入")
    src.add_argument("--image", type=Path, help="单张图片路径")
    src.add_argument("--dir", type=Path, help="图片目录（批量）")
    src.add_argument("--no-recursive", action="store_true", help="目录不递归")

    w = ap.add_argument_group("权重")
    w.add_argument("--weights", type=Path, help="扁平单模型 best.pt（指定后忽略 L1/L2）")
    w.add_argument("--l1", type=Path, help=f"第一级权重，默认 {DEFAULT_L1.relative_to(ROOT)}")
    w.add_argument("--l2", type=Path, help=f"第二级权重，默认 {DEFAULT_L2.relative_to(ROOT)}")
    w.add_argument("--aug-mode", choices=["finger", "plain", "default"],
                   help="预处理模式，留空则读 checkpoint（老权重按 finger）")

    o = ap.add_argument_group("输出")
    o.add_argument("--topk", type=int, default=3, help="返回前 k 个候选")
    o.add_argument("--device", choices=["cuda", "cpu"], help="推理设备，留空自动")
    o.add_argument("--live-threshold", type=float, default=0.5,
                   help="第一级判真人的概率阈值（安全场景可调高）")
    o.add_argument("--json", type=Path, help="把结果写入 JSON")
    o.add_argument("--csv", type=Path, help="批量模式把结果写入 CSV")
    args = ap.parse_args()

    if not args.image and not args.dir:
        ap.error("请至少提供 --image 或 --dir")

    predictor = build_predictor(args)
    info = predictor.info()
    mode = info.get("mode", "flat")
    print("=" * 68)
    if mode == "cascade":
        print(f"两级级联  L1={info['stage1']['model']}({info['stage1']['params_m']}M)  "
              f"L2={info['stage2']['model']}({info['stage2']['params_m']}M)")
        print(f"设备={info['device']}  阈值={info['live_threshold']}  "
              f"预处理={info['stage1']['aug_mode']}")
    else:
        print(f"扁平模型  {info['model']}({info['params_m']}M)  设备={info['device']}  "
              f"预处理={info['aug_mode']}  类别数={len(info['classes'])}")
    print("=" * 68)

    files: list[Path] = []
    if args.image:
        files.append(args.image)
    if args.dir:
        files.extend(find_images(args.dir, recursive=not args.no_recursive))
    if not files:
        print("没有找到图片")
        return 1

    rows: list[dict] = []
    t_all = time.time()

    for p in files:
        try:
            with Image.open(p) as im:
                im.load()
                res = predictor.predict(im, topk=args.topk)
                size = list(im.size)
        except Exception as e:                          # noqa: BLE001
            print(f"  [跳过] {p.name}: {e}")
            continue

        verdict, detail = fmt_verdict(res)
        rows.append({
            "file": str(p),
            "name": p.name,
            "verdict": verdict,
            "detail": detail,
            "is_live": res.get("is_live", None),
            "pred": res["pred"],
            "conf": res["conf"],
            "latency_ms": res["latency_ms"],
            "size": f"{size[0]}x{size[1]}",
        })

        if len(files) == 1:
            print(f"文件    : {p.name}  ({size[0]}×{size[1]})")
            print(f"结论    : {verdict}")
            print(f"详情    : {detail}")
            print(f"耗时    : {res['latency_ms']} ms")
            if res.get("topk"):
                print("\n候选概率：")
                for it in res["topk"]:
                    print(f"  {it['name_zh']:<14} {it['prob'] * 100:6.2f}%  "
                          f"{'█' * max(1, int(it['prob'] * 30))}")
            if mode == "cascade":
                print(f"\n第一级: p(real)={res['stage1']['p_real']:.4f}  "
                      f"p(fake)={res['stage1']['p_fake']:.4f}")
        else:
            live = "真人" if res.get("is_live") else "伪造"
            print(f"  {p.name:<34} {live:<4} {verdict:<18} {res['conf'] * 100:6.2f}%  "
                  f"{res['latency_ms']:6.1f}ms")

    # ---------------------------------------------------------------- 汇总
    if len(rows) > 1:
        n = len(rows)
        live_n = sum(1 for r in rows if r["is_live"])
        print("-" * 68)
        print(f"共 {n} 张  真人 {live_n}  伪造 {n - live_n}  "
              f"平均耗时 {sum(r['latency_ms'] for r in rows) / n:.1f} ms/张  "
              f"总耗时 {time.time() - t_all:.1f}s")

    if args.json:
        payload = {"info": info, "results": rows}
        if len(rows) == 1:
            payload["result"] = rows[0]
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        print(f"\n已写入 JSON: {args.json}")

    if args.csv and len(rows) > 1:
        with args.csv.open("w", newline="", encoding="utf-8-sig") as f:
            wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wtr.writeheader()
            wtr.writerows(rows)
        print(f"已写入 CSV: {args.csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
