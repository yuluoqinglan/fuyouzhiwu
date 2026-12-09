#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
build_livdet_generic.py — 通用版 LivDet 构建器（适配 2011 / 2013 / 2015）

与 2011 专用版的差异（都是实际踩出来的）
----------------------------------------
1. 标签词：2011/2013 用 `Spoof`，2015 用 `Fake` → 两者都识别
2. 材料名大小写/空格不一：`Ecoflex`/`EcoFlex`、`Body Double`/`BodyDouble`、
   `Gelatin`/`Gelatine`、`Playdoh`/`PlayDoh` → 统一归一化
3. macOS 垃圾文件：`._xxxx.bmp`（AppleDouble）必须过滤，否则会混进数据
4. 非法目录：`Time_Series`、`Unknown` 等非传感器目录要跳过
5. 类别集合不固定（2011 有 7 种材料，2015 只有 3 种）→ 自动推导

划分
----
默认**按 (传感器, 受试者) 重新划分**，避免"同一根手指的真人图在训练集、
假指模图在测试集"这种泄漏（LivDet 原版划分实测存在该问题）。

用法:
    python build_livdet_generic.py \
        --zip "D:\\...\\LivDet2015_normalized.zip" \
        --out "D:\\数据集文件\\指纹\\livdet15_cls" \
        --split-mode subject --seed 42
"""
import argparse
import csv
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

# 材料名归一化（key 为去空格/下划线/连字符后的小写）
MAT_MAP = {
    "gelatin": "Gelatin", "gelatine": "Gelatin", "gel": "Gelatin",
    "latex": "Latex",
    "woodglue": "WoodGlue", "wood": "WoodGlue",
    "silicone": "Silicone", "silgum": "Silicone", "silicon": "Silicone",
    "modasil": "Modasil",
    "playdoh": "Playdoh", "playdough": "Playdoh", "playdough2": "Playdoh",
    "ecoflex": "EcoFlex", "eco": "EcoFlex",
    "bodydouble": "BodyDouble", "body": "BodyDouble",
    "na": "Live", "none": "Live", "live": "Live",
}
CLASS_ORDER_PREF = ["Live", "Gelatin", "Latex", "WoodGlue", "Silicone",
                    "Playdoh", "EcoFlex", "BodyDouble", "Modasil"]
CLASS_CN = {
    "Live": "真人活体", "Gelatin": "明胶", "Latex": "乳胶",
    "WoodGlue": "木胶", "Silicone": "硅胶", "Playdoh": "橡皮泥",
    "EcoFlex": "硅橡胶", "BodyDouble": "高仿翻模", "Modasil": "改性硅胶",
}
IMG_EXT = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")


def norm_material(s):
    k = re.sub(r"[\s_\-\.]", "", str(s)).lower()
    return MAT_MAP.get(k)


def parse_path(p):
    """返回 (split, sensor, label_raw, material_raw, subject) 或 None"""
    parts = [x for x in p.replace("\\", "/").split("/") if x]
    if len(parts) < 5:
        return None
    # 找 split 的位置（有的包根目录名在前，有的没有）
    split = None
    idx = None
    for i, x in enumerate(parts):
        if x.lower() in ("train", "val", "test", "validation"):
            split = "val" if x.lower() == "validation" else x.lower()
            idx = i
            break
    if split is None:
        return None
    rest = parts[idx + 1:]
    if len(rest) < 3:
        return None
    sensor = rest[0]
    # 非传感器目录跳过
    if sensor.lower() in ("time_series", "timeseries", "unknown"):
        return None
    label = rest[1]
    material = rest[2] if len(rest) >= 3 else "na"
    fname = parts[-1]
    stem = fname.rsplit(".", 1)[0]
    toks = stem.split("_")
    raw = toks[4] if len(toks) > 4 else "NA"
    # Biometrika/Italdata 的 ID 形如 `002.1TamRltlBmk`：点号前是受试者，
    # 后面编码手别/手指；CrossMatch/Swipe 的 `0274139` 不受影响
    _head = raw.split(".")[0]
    _m = re.match(r"^(\d+)", _head)
    subject = _m.group(1) if _m else _head
    if not subject:
        subject = "NA"
    return split, sensor, label, material, subject


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-mode", dest="split_mode", default="subject",
                    choices=["official", "subject"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--jpeg-quality", type=int, default=92)
    ap.add_argument("--min-per-class", type=int, default=100,
                    help="样本数少于此值的类别直接丢弃")
    args = ap.parse_args()

    zp, out = Path(args.zip), Path(args.out)
    if not zp.exists():
        print(f"[错误] zip 不存在: {zp}")
        return 2

    print("=== 扫描 zip ===")
    ents = []
    dropped = Counter()
    n_skip = Counter()
    with zipfile.ZipFile(zp) as z:
        for info in z.infolist():
            n = info.filename.replace("\\", "/")
            base = n.split("/")[-1]
            if base.startswith("._"):
                n_skip["macOS垃圾文件"] += 1
                continue
            if not n.lower().endswith(IMG_EXT):
                continue
            pr = parse_path(n)
            if pr is None:
                n_skip["路径不匹配"] += 1
                continue
            split, sensor, label, material, subject = pr
            if label.lower() == "live":
                cls = "Live"
            else:
                cls = norm_material(material)
                if cls is None:
                    dropped[material] += 1
                    continue
            ents.append((info, split, sensor, label, material, subject, cls))

    print(f"  可用样本: {len(ents)}")
    if n_skip:
        print(f"  跳过: {dict(n_skip)}")
    if dropped:
        print(f"  未识别材料(已跳过): {dict(dropped)}")

    cnt = Counter(e[6] for e in ents)
    # 按优先级排序类别
    classes = [c for c in CLASS_ORDER_PREF if cnt.get(c, 0) >= args.min_per_class]
    small = {c: v for c, v in cnt.items() if v < args.min_per_class}
    if small:
        print(f"  丢弃样本过少的类(<{args.min_per_class}): {small}")
    ents = [e for e in ents if e[6] in classes]
    cnt = Counter(e[6] for e in ents)

    print("\n=== 类别分布 ===")
    for c in classes:
        print(f"  {c:<12}({CLASS_CN.get(c,'?'):<8}) {cnt[c]:>6}")
    print(f"  合计 {sum(cnt.values())}")

    sensors = sorted({e[2] for e in ents})
    print(f"\n=== 传感器 ({len(sensors)}) ===")
    for s in sensors:
        print(f"  {s:<18} {sum(1 for e in ents if e[2]==s):>6}")

    # ---------- 划分 ----------
    if args.split_mode == "subject":
        import random
        groups = sorted({(e[2], e[5]) for e in ents})
        rnd = random.Random(args.seed)
        rnd.shuffle(groups)
        m = len(groups)
        n_te = max(1, int(round(m * args.test_frac)))
        n_va = max(1, int(round(m * args.val_frac)))
        te_g = set(groups[:n_te])
        va_g = set(groups[n_te:n_te + n_va])
        def sp_of(sensor, subject):
            g = (sensor, subject)
            return "test" if g in te_g else ("val" if g in va_g else "train")
        ents = [(e[0], sp_of(e[2], e[5]), e[2], e[3], e[4], e[5], e[6]) for e in ents]
        print(f"\n=== 按(传感器,受试者)重划: {m} 组 -> "
              f"train {m-n_te-n_va} / val {n_va} / test {n_te} ===")
        subj = defaultdict(set)
        for e in ents:
            subj[e[1]].add((e[2], e[5]))
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            inter = subj[a] & subj[b]
            print(f"  {a} ∩ {b}: {len(inter)} 重叠  " + ("✔" if not inter else "❌"))

    # ---------- 写盘 ----------
    print("\n=== 转换写盘 ===")
    written = Counter()
    per = defaultdict(Counter)
    meta = []
    n = 0
    with zipfile.ZipFile(zp) as z:
        for info, split, sensor, label, material, subject, cls in ents:
            d = out / split / f"{cls}_{CLASS_CN.get(cls,cls)}"
            d.mkdir(parents=True, exist_ok=True)
            idx = per[split][cls]
            fp = d / f"{cls}_{sensor}_{subject}_{idx:05d}.jpg"
            try:
                raw = z.read(info)
                with Image.open(io.BytesIO(raw)) as im:
                    im.convert("L").save(fp, "JPEG", quality=args.jpeg_quality)
            except Exception:
                continue
            per[split][cls] += 1
            written[split] += 1
            meta.append({"file": fp.name, "split": split, "sensor": sensor,
                         "label": label, "material_raw": material, "class": cls,
                         "subject": subject, "oracle": info.filename})
            n += 1
            if n % 3000 == 0:
                print(f"  已处理 {n}/{len(ents)}", flush=True)

    # ---------- 汇总 ----------
    print("\n=== 汇总 ===")
    hdr = f"{'split':<8}" + "".join(f"{c[:9]:>11}" for c in classes) + f"{'合计':>9}"
    print(hdr); print("-"*len(hdr))
    tot = Counter()
    for sp in ("train", "val", "test"):
        row = [per[sp][c] for c in classes]
        print(f"{sp:<8}" + "".join(f"{v:>11}" for v in row) + f"{sum(row):>9}")
        for c in classes:
            tot[c] += per[sp][c]
    print("-"*len(hdr))
    print(f"{'合计':<8}" + "".join(f"{tot[c]:>11}" for c in classes)
          + f"{sum(tot.values()):>9}")

    info = {
        "source_zip": str(zp), "out": str(out),
        "classes": classes, "class_cn": {c: CLASS_CN.get(c, c) for c in classes},
        "counts_by_class": dict(tot),
        "counts_by_split": dict(written),
        "counts_by_split_class": {s: dict(per[s]) for s in ("train","val","test")},
        "total": sum(tot.values()),
        "sensors": sensors,
        "split_mode": args.split_mode, "seed": args.seed,
        "skipped": dict(n_skip), "dropped_material": dict(dropped),
        "min_per_class": args.min_per_class,
        "image_mode": "grayscale -> JPEG",
    }
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metadata.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=["file","split","sensor","label",
                                          "material_raw","class","subject","oracle"])
        wr.writeheader(); wr.writerows(meta)
    (out / "dataset_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n清单: {out / 'dataset_info.json'}")
    print(f"输出: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
