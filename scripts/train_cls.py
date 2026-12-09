#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_cls.py — 标准 CNN 图像分类训练与对比（不使用 YOLO）

用 torchvision 的经典分类网络，在同一数据划分、同一超参下训练并对比。

支持的模型（torchvision，均使用 ImageNet 预训练权重做迁移学习）：
    resnet18 / resnet34 / resnet50
    efficientnet_b0 / efficientnet_b1
    mobilenet_v3_small / mobilenet_v3_large
    vgg16
    vit_b_16

用法:
    # 单模型
    python scripts/train_cls.py --model resnet18 --epochs 15

    # 多模型对比（≥3 个）
    python scripts/train_cls.py --model resnet18 resnet50 efficientnet_b0 --epochs 15

    # 快速冒烟
    python scripts/train_cls.py --model resnet18 --epochs 1 --subset 2000
"""
import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch
from torch.utils.data import Dataset

os.environ.setdefault("PYTHONUTF8", "1")

MODELS = ["resnet18", "resnet34", "resnet50",
          "efficientnet_b0", "efficientnet_b1",
          "mobilenet_v3_small", "mobilenet_v3_large",
          "vgg16", "vit_b_16", "densenet121", "convnext_tiny", "swin_t"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ShuffledLabel(Dataset):
    """把标签按比例随机重排，用于验证代码正确性 / 检测数据泄漏。

    shuffle_frac=1.0 => 全部标签随机重排（双射保持标签集合不变），
    此时模型不可能学到真实规律，准确率应落在随机水平 1/num_classes。
    若打乱后准确率仍然很高，说明训练/评估代码有 bug 或存在数据泄漏。

    必须是模块级类：Windows 下 DataLoader 多进程需要 pickle 该对象。
    """

    def __init__(self, base, frac: float, seed: int):
        self.base = base
        n = len(base.samples)
        g = torch.Generator().manual_seed(seed)
        k = int(round(n * frac))
        perm_idx = set(torch.randperm(n, generator=g)[:k].tolist())
        perm_lab = torch.randperm(len(base.classes), generator=g).tolist()
        # 旧标签 -> 新标签 的映射（保持双射，类别集合不变）
        self.shuffled = {i: perm_lab[base.samples[i][1]] for i in perm_idx}
        self.samples = [(p, self.shuffled.get(i, l))
                        for i, (p, l) in enumerate(base.samples)]
        self.imgs = self.samples
        self.targets = [l for _, l in self.samples]
        self.classes = base.classes
        self.class_to_idx = base.class_to_idx

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, _ = self.base[i]
        return img, self.shuffled.get(i, self.base.samples[i][1])


def build_model(name: str, num_classes: int, pretrained: bool = True):
    """构建 torchvision 分类模型，替换最后一层为 num_classes。"""
    import torch.nn as nn
    from torchvision import models

    if name not in MODELS:
        raise ValueError(f"不支持的模型: {name}，可选 {MODELS}")

    weights = "DEFAULT" if pretrained else None
    try:
        m = getattr(models, name)(weights=weights)
    except Exception:
        m = getattr(models, name)(weights=None)

    # 依据不同结构替换分类头
    if name.startswith("resnet"):
        in_f = m.fc.in_features
        m.fc = nn.Linear(in_f, num_classes)
    elif name.startswith("efficientnet"):
        in_f = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_f, num_classes)
    elif name.startswith("mobilenet_v3"):
        in_f = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_f, num_classes)
    elif name == "vgg16":
        in_f = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_f, num_classes)
    elif name == "vit_b_16":
        in_f = m.heads.head.in_features
        m.heads.head = nn.Linear(in_f, num_classes)
    elif name == "densenet121":
        in_f = m.classifier.in_features
        m.classifier = nn.Linear(in_f, num_classes)
    elif name == "convnext_tiny":
        in_f = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_f, num_classes)
    elif name == "swin_t":
        in_f = m.head.in_features
        m.head = nn.Linear(in_f, num_classes)
    return m


def build_loaders(data_root: Path, imgsz: int, batch: int, workers: int,                  subset: int = 0, shuffle_frac: float = 0.0,
                  shuffle_seed: int = 1234, aug_mode: str = "default"):
    """构建 train/val 数据加载器。训练集含数据增强，验证集仅缩放+标准化。

    aug_mode:
      "default" —— 图像分类常规增强（随机裁剪 + 水平翻转 + 旋转 + 色彩抖动）
      "finger"  —— 指纹专用：**不裁剪、不翻转、不旋转**
                   （材料/翻模痕迹常在图像边缘，裁剪会切掉证据；
                     指纹有方向性，翻转会破坏脊线走向）
                   改为整图缩放 + 轻微平移/缩放 + 色彩抖动
      "plain"   —— 通用整图缩放（仅微弱色彩抖动）
    """
    import torch
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms

    if aug_mode in ("plain", "finger"):
        # 这两种都**不做随机裁剪**，避免裁掉关键证据
        #   finger : 指纹 —— 材料痕迹发生在图像边缘，裁剪会裁掉证据
        #   plain  : 通用"整图缩放"
        if aug_mode == "finger":
            tfs = [transforms.Resize((imgsz, imgsz))]
            # 指纹轻微平移/缩放是真实采集差异，但不做旋转（会让翻模痕迹方向错乱）
            tfs.append(transforms.RandomAffine(degrees=0, translate=(0.03, 0.03),
                                               scale=(0.97, 1.03)))
            tfs.append(transforms.ColorJitter(0.10, 0.10, 0.10, 0.02))
        else:
            tfs = [transforms.Resize((imgsz, imgsz)),
                   transforms.ColorJitter(0.08, 0.08, 0.08, 0.02)]
        train_tf = transforms.Compose(tfs + [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        eval_tf = transforms.Compose([
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(imgsz, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(0.15, 0.15, 0.15, 0.03),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        eval_tf = transforms.Compose([
            transforms.Resize(int(imgsz * 1.14)),
            transforms.CenterCrop(imgsz),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    ds_tr = datasets.ImageFolder(str(data_root / "train"), transform=train_tf)
    ds_va = datasets.ImageFolder(str(data_root / "val"), transform=eval_tf)
    if subset and subset < len(ds_tr):
        g = torch.Generator().manual_seed(42)
        idx = torch.randperm(len(ds_tr), generator=g)[:subset].tolist()
        ds_tr = Subset(ds_tr, idx)
        print(f"  [subset] 训练集截取 {subset} 张用于快速验证")

    # ---- 标签打乱（用于验证代码正确性 / 检测数据泄漏）----
    #   shuffle_frac=1.0 表示全部标签随机重排，此时模型不可能学到东西，
    #   准确率应落在随机水平(1/num_classes)。若仍很高 => 代码有 bug 或数据泄漏。
    if shuffle_frac and shuffle_frac > 0:
        ds_tr = ShuffledLabel(ds_tr, shuffle_frac, shuffle_seed)
        ds_va = ShuffledLabel(ds_va, shuffle_frac, shuffle_seed + 999)
        print(f"  [打乱] 训练/验证标签各随机重排 {shuffle_frac*100:.0f}%"
              f"（seed={shuffle_seed}）")

    dl_tr = DataLoader(ds_tr, batch_size=batch, shuffle=True, num_workers=workers,
                       pin_memory=True, drop_last=True,
                       persistent_workers=(workers > 0))
    dl_va = DataLoader(ds_va, batch_size=batch, shuffle=False, num_workers=workers,
                       pin_memory=True, persistent_workers=(workers > 0))
    return dl_tr, dl_va, ds_tr.dataset.classes if hasattr(ds_tr, "dataset") else ds_tr.classes


def evaluate(model, loader, device, criterion, num_classes):
    import torch
    model.eval()
    loss_sum, n = 0.0, 0
    top1, top5 = 0, 0
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    # no_grad：评估不建计算图，省显存（4GB 显卡下必须）
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            loss = criterion(out, y)
            loss_sum += loss.item() * y.size(0)
            n += y.size(0)
            # k 不能超过类别数：K<5 的数据集（如 3 类）下 topk(5) 会报
            # "selected index k out of range"
            k = min(5, out.size(1))
            _, pred = out.topk(k, 1, True, True)
            pred = pred.t()
            correct = pred.eq(y.view(1, -1).expand_as(pred))
            top1 += correct[:1].reshape(-1).float().sum().item()
            top5 += correct[:k].reshape(-1).float().sum().item()
            for t, p in zip(y.view(-1).cpu(), pred[0].cpu()):
                cm[int(t), int(p)] += 1
    return loss_sum / max(1, n), top1 / max(1, n), top5 / max(1, n), cm


def train_one(name, args, data_root: Path, outroot: Path):
    import torch
    import torch.nn as nn
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR

    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    print(f"\n{'='*78}\n[模型] {name}\n{'='*78}")
    print(f"设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    dl_tr, dl_va, classes = build_loaders(data_root, args.imgsz, args.batch,
                                          args.workers, args.subset,
                                          args.shuffle_frac, args.shuffle_seed,
                                          args.aug_mode)
    num_classes = len(classes)
    print(f"类别({num_classes}): {classes}")
    print(f"训练批次数: {len(dl_tr)}   验证批次数: {len(dl_va)}")

    # ---- 关键：模型间彻底释放显存 ----
    # 4GB 显存下，上一个模型训练完仍有大量缓存占用，直接加载新模型会 OOM。
    import gc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    model = build_model(name, num_classes, pretrained=not args.no_pretrained).to(device)
    n_param = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"参数量: {n_param:.2f} M")
    if device.type == "cuda":
        print(f"显存已用: {torch.cuda.memory_allocated()/1024**2:.0f} MB"
              f" / 已保留 {torch.cuda.memory_reserved()/1024**2:.0f} MB")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and args.amp))

    run_dir = outroot / name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc",
                                "val_loss", "val_top1", "val_top5", "lr", "sec"])

    best_top1, best_epoch, t_start = 0.0, 0, time.time()
    hist = []
    patience_cnt = 0

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, corr, n = 0.0, 0, 0
        for x, y in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda" and args.amp)):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            if args.clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item() * y.size(0)
            corr += (out.argmax(1) == y).sum().item()
            n += y.size(0)

        tr_loss, tr_acc = loss_sum / max(1, n), corr / max(1, n)
        va_loss, va_top1, va_top5, cm = evaluate(model, dl_va, device, criterion, num_classes)
        sched.step()
        dt = time.time() - t0

        lr_now = opt.param_groups[0]["lr"]
        print(f"  epoch {ep:>2}/{args.epochs}  train_loss={tr_loss:.4f} acc={tr_acc:.4f} | "
              f"val_loss={va_loss:.4f} top1={va_top1:.4f} top5={va_top5:.4f} | "
              f"{dt:.0f}s  lr={lr_now:.2e}")

        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, f"{tr_loss:.6f}", f"{tr_acc:.6f}",
                                    f"{va_loss:.6f}", f"{va_top1:.6f}",
                                    f"{va_top5:.6f}", f"{lr_now:.8f}", f"{dt:.1f}"])
        hist.append({"epoch": ep, "train_loss": tr_loss, "train_acc": tr_acc,
                     "val_loss": va_loss, "val_top1": va_top1, "val_top5": va_top5})

        if va_top1 > best_top1:
            best_top1, best_epoch = va_top1, ep
            torch.save({"model": name, "state_dict": model.state_dict(),
                        "classes": classes, "imgsz": args.imgsz,
                        "aug_mode": args.aug_mode,
                        "epoch": ep, "val_top1": va_top1},
                       run_dir / "best.pt")
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                print(f"  早停: 连续 {args.patience} 轮未提升")
                break

    total_min = (time.time() - t_start) / 60
    print(f"  最佳 val Top-1 = {best_top1:.4f} (epoch {best_epoch})  用时 {total_min:.1f} 分钟")

    meta = {"model": name, "params_M": round(n_param, 2), "best_val_top1": round(best_top1, 4),
            "best_epoch": best_epoch, "epochs_run": len(hist), "train_minutes": round(total_min, 2),
            "imgsz": args.imgsz, "batch": args.batch, "lr": args.lr,
            "label_smoothing": args.label_smoothing, "classes": classes,
            "history": hist, "subset": args.subset,
            "shuffle_frac": args.shuffle_frac, "shuffle_seed": args.shuffle_seed,
            "confusion_val": cm.tolist()}
    (run_dir / "train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main():
    here = Path(__file__).resolve().parent
    proj = here.parent

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", default=["resnet18", "resnet50", "efficientnet_b0"])
    ap.add_argument("--data", default=str(proj / "data" / "rice_cls"))
    ap.add_argument("--out", default=str(proj / "runs" / "cls"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=0.0, help="梯度裁剪(0=关闭)")
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--device", default="0")
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--subset", type=int, default=0, help="仅用部分训练数据(调试)")
    ap.add_argument("--shuffle-frac", dest="shuffle_frac", type=float, default=0.0,
                    help="故意打乱标签的比例 0~1（1.0=全部打乱，用于验证代码正确性）")
    ap.add_argument("--shuffle-seed", dest="shuffle_seed", type=int, default=1234,
                    help="标签打乱的随机种子")
    ap.add_argument("--aug-mode", dest="aug_mode", default="default",
                    choices=["default", "finger", "plain"],
                                        help="default=常规；finger=指纹（不裁剪不旋转）；plain=仅整图缩放")
    args = ap.parse_args()

    data = Path(args.data)
    if not (data / "train").is_dir():
        print(f"ERROR: 找不到训练目录 {data/'train'}，先运行 scripts/prepare_dataset.py")
        return 2

    try:
        import torch  # noqa
    except ImportError:
        print("ERROR: 未安装 torch")
        return 2

    outroot = Path(args.out)
    outroot.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("标准 CNN 图像分类训练（torchvision，不使用 YOLO）")
    print(f"数据集: {data}")
    print(f"模型  : {', '.join(args.model)}")
    print(f"超参  : epochs={args.epochs} imgsz={args.imgsz} batch={args.batch} "
          f"lr={args.lr} workers={args.workers}")
    print("=" * 78)

    results = []
    for i, name in enumerate(args.model, 1):
        print(f"\n### [{i}/{len(args.model)}] {name}")

        def _attempt(batch: int):
            """按给定 batch 跑一次完整训练（含构建/训练/评估）。"""
            old = args.batch
            args.batch = batch
            try:
                return train_one(name, args, data, outroot)
            finally:
                args.batch = old

        try:
            results.append(_attempt(args.batch))
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                # 4GB 显存下 resnet50/efficientnet 等较大模型需要更小 batch。
                # 逐级降 batch 重试，直到 batch=4。
                ok = False
                for nb in (args.batch // 2, args.batch // 4, 4):
                    nb = max(4, nb)
                    if nb >= args.batch:
                        continue
                    print(f"!! {name} CUDA OOM，降 batch 到 {nb} 重试")
                    try:
                        import torch
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    try:
                        results.append(_attempt(nb))
                        print(f"   ✔ 以 batch={nb} 成功")
                        ok = True
                        break
                    except RuntimeError as e2:
                        if "out of memory" not in str(e2).lower():
                            print(f"!! {name} batch={nb} 非 OOM 失败，完整堆栈：")
                            traceback.print_exc()
                            ok = True   # 已打印，不再重复
                            break
                        print(f"   ✘ batch={nb} 仍 OOM")
                    except Exception:
                        print(f"!! {name} batch={nb} 失败，完整堆栈：")
                        traceback.print_exc()
                        ok = True
                        break
                if not ok:
                    print(f"!! {name} 所有 batch 规格均 OOM，跳过该模型")
            else:
                # 打印完整堆栈，避免只看到一行摘要导致难以定位
                print(f"!! {name} 失败，完整堆栈：")
                traceback.print_exc()
        except Exception:
            print(f"!! {name} 失败，完整堆栈：")
            traceback.print_exc()

    if not results:
        print("\n没有成功的模型")
        return 1

    results.sort(key=lambda r: r["best_val_top1"], reverse=True)
    cmp_path = outroot / "cls_comparison.csv"
    cols = ["rank", "model", "best_val_top1", "params_M", "train_minutes",
            "best_epoch", "epochs_run", "subset"]
    with open(cmp_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([c for c in cols if c != "rank"])
        for i, r in enumerate(results, 1):
            w.writerow([i] + [r.get(c, "") for c in cols if c != "rank"])

    print("\n" + "=" * 78)
    print("对比结果（按验证集 Top-1 降序）")
    print("=" * 78)
    print(f"{'#':<3}{'模型':<20}{'Val Top-1':>11}{'参数量':>10}{'训练(min)':>11}{'最佳轮':>8}")
    print("-" * 78)
    for i, r in enumerate(results, 1):
        print(f"{i:<3}{r['model']:<20}{r['best_val_top1']:>11.4f}"
              f"{r['params_M']:>9.2f}M{r['train_minutes']:>11.1f}{r['best_epoch']:>8}")
    print("=" * 78)
    print(f"汇总 CSV: {cmp_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
