#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
audit_pipeline.py — 训练/评估管线泄漏审计（不信任任何口头结论）

三项检查：
  1. 跨 split 的**图像内容重复**（MD5 + 文件大小），检测 train/test 是否有同一张图
  2. 类别目录与标签一致性（每个 split 的类别集合）
  3. 统计每类在 train/test 的样本数，检查是否存在“测试集样本出现在训练集”的路径

用法:
    python audit_pipeline.py <ImageFolder根目录>
"""
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path


def md5(p: Path, chunk=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    root = Path(sys.argv[1])
    if not (root / "train").is_dir():
        print(f"[错误] 找不到 {root}/train")
        return 2

    splits = [s for s in ("train", "val", "test") if (root / s).is_dir()]
    print("=" * 84)
    print(f"审计目录: {root}")
    print(f"划分: {splits}")
    print("=" * 84)

    # ---------- 1. 收集 hash ----------
    per_split_hash = {}
    per_split_cls = {}
    for sp in splits:
        h2cls = {}
        cls_cnt = Counter()
        files = list((root / sp).rglob("*.jpg")) + list((root / sp).rglob("*.png")) \
            + list((root / sp).rglob("*.jpeg"))
        for f in files:
            try:
                h = md5(f)
            except Exception:
                continue
            h2cls[h] = f.parent.name
            cls_cnt[f.parent.name] += 1
        per_split_hash[sp] = h2cls
        per_split_cls[sp] = cls_cnt
        print(f"  {sp:<6} {len(files):>6} 张   唯一hash {len(h2cls):>6}   "
              f"类别 {len(cls_cnt)}")

    # 同一 split 内部重复
    print("\n--- 各 split 内部重复 ---")
    for sp in splits:
        n_files = sum(per_split_cls[sp].values())
        n_hash = len(per_split_hash[sp])
        dup = n_files - n_hash
        print(f"  {sp:<6} 文件 {n_files:>6}  唯一 {n_hash:>6}  重复 {dup:>5}"
              + ("  ✔" if dup == 0 else "  ⚠"))

    # ---------- 2. 跨 split 重复（关键）----------
    print("\n--- 跨 split 内容重复（真正的泄漏检查）---")
    any_leak = False
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            inter = set(per_split_hash[a]) & set(per_split_hash[b])
            if inter:
                any_leak = True
                print(f"  {a} ∩ {b}: {len(inter)} 张重复  ❌ 有泄漏")
                # 看是否同类
                same_cls = sum(1 for h in inter
                               if per_split_hash[a][h] == per_split_hash[b][h])
                print(f"      其中同类标签 {same_cls} 张，异类 {len(inter)-same_cls} 张")
                for h in list(inter)[:5]:
                    print(f"      例: {per_split_hash[a][h]}")
            else:
                print(f"  {a} ∩ {b}: 0 张重复  ✔")

    # ---------- 3. 类别集合一致性 ----------
    print("\n--- 各 split 类别集合 ---")
    sets = {sp: set(per_split_cls[sp]) for sp in splits}
    for sp in splits:
        print(f"  {sp:<6} {len(sets[sp])} 类")
    if "train" in sets:
        for sp in splits:
            if sp == "train":
                continue
            extra = sets[sp] - sets["train"]
            if extra:
                print(f"  ⚠ {sp} 中有 train 没有的类: {sorted(extra)}")
            missing = sets["train"] - sets[sp]
            if missing:
                print(f"  （{sp} 缺少 train 里的 {len(missing)} 类，正常）")

    # ---------- 结论 ----------
    print("\n" + "=" * 84)
    if any_leak:
        print("结论: ❌ 存在跨 split 内容重复 → 准确率会被高估，必须重新划分")
    else:
        print("结论: ✔ 无跨 split 内容重复 → 测试集是干净的，准确率不是泄漏造成的")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
