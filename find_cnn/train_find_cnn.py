# -*- coding: utf-8 -*-
"""找物品小 CNN（23 类多标签）训练脚本。

数据来源：
  1. find_bank/icons 下的官方物品图标（按 items.json 归类到 23 个物品类别）
  2. find_bank/custom_icons 下的实机自学习图标（按 custom_items.json 归类）

说明：
  - 官方图标是 80x80 米黄底，实机格子是 59x50 浅蓝底；训练时把官方图标抠出前景，
    贴到模拟实机格底上，再做旋转/缩放/亮度/模糊/JPEG 噪声增强，避免模型记住底色。
  - 实机图标直接作为 59x50 格子使用并增强。
  - items.json 里“九转回魂丹/佛光舍利子”同时属于「三级药品」和「复活药」，
    因此输出层用 23 个 sigmoid 做多标签，而不是强行二选一。

用法：
  python find_cnn/train_find_cnn.py
  python find_cnn/train_find_cnn.py --epochs 24 --finetune-epochs 6
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
BANK_DIR = ROOT / "find_bank"
OUT_DIR = ROOT / "find_cnn" / "out"
# 帮派与师门两个项目的图标库一起训练（同一种游戏物品、同一套图标）
DEFAULT_BANK_DIRS = [str(BANK_DIR), r"D:\MHXY_RECORDER\find_bank"]

TILE_W, TILE_H = 59, 50
IN_W, IN_H = 64, 56
MEAN, STD = 0.5, 0.25


def imread(path: Path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def icon_mask(img: np.ndarray) -> np.ndarray:
    """同 finditem.icon_mask：按边框主色抠官方图标前景。"""
    a = img.astype(np.int16)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(border, axis=0)
    d = np.abs(a - bg).sum(axis=2)
    m = (d > 40).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def make_tile_bg(rng: np.random.Generator) -> np.ndarray:
    """模拟实机浅蓝格底（BGR），带轻微渐变与噪声。"""
    base = np.array([251.0, 221.0, 209.0], np.float32)  # BGR
    xx = np.linspace(-7.0, 1.0, TILE_W, dtype=np.float32)[None, :, None]
    yy = np.linspace(-1.5, 1.5, TILE_H, dtype=np.float32)[:, None, None]
    grad = np.array([0.9, 1.05, 1.05], np.float32)[None, None, :]
    bg = base[None, None, :] + xx * grad + yy * np.array([0.8, 0.9, 0.8], np.float32)
    bg = bg + rng.normal(0.0, 1.4, bg.shape).astype(np.float32)
    return np.clip(bg, 0, 255).astype(np.uint8)


def official_to_tile(icon: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """官方图标抠前景后贴到 59x50 实机风格格底。"""
    m = icon_mask(icon)
    if int(m.sum()) < 30:
        m = np.ones(icon.shape[:2], np.uint8)
    ys, xs = np.where(m > 0)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = icon[y0:y1, x0:x1]
    cm = m[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    target = float(rng.uniform(36.0, 44.0))
    scale = target / max(ch, cw)
    nw = max(4, min(TILE_W - 4, int(round(cw * scale))))
    nh = max(4, min(TILE_H - 4, int(round(ch * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    crop_r = cv2.resize(crop, (nw, nh), interpolation=interp)
    m_r = cv2.resize((cm * 255).astype(np.uint8), (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    m_r = cv2.GaussianBlur(m_r, (3, 3), 0.45)
    alpha = m_r[..., None]
    bg = make_tile_bg(rng)
    px = int(round((TILE_W - nw) / 2 + rng.integers(-2, 3)))
    py = int(round((TILE_H - nh) / 2 + rng.integers(-2, 3)))
    px = max(0, min(TILE_W - nw, px))
    py = max(0, min(TILE_H - nh, py))
    roi = bg[py:py + nh, px:px + nw].astype(np.float32)
    bg[py:py + nh, px:px + nw] = np.clip(roi * (1.0 - alpha) + crop_r * alpha, 0, 255).astype(np.uint8)
    return bg


def augment_tile(tile: np.ndarray, rng: np.random.Generator, strong: bool = True) -> np.ndarray:
    """通用增强：小旋转缩放平移、颜色扰动、模糊、噪声、JPEG。"""
    h, w = tile.shape[:2]
    out = tile
    if rng.random() < 0.85:
        angle = float(rng.uniform(-5.0, 5.0) if strong else rng.uniform(-3.0, 3.0))
        scale = float(rng.uniform(0.92, 1.08) if strong else rng.uniform(0.96, 1.04))
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        mat[0, 2] += float(rng.uniform(-1.8, 1.8) if strong else rng.uniform(-1.0, 1.0))
        mat[1, 2] += float(rng.uniform(-1.5, 1.5) if strong else rng.uniform(-0.8, 0.8))
        out = cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    if strong:
        hsv[..., 0] = np.clip(hsv[..., 0] + float(rng.uniform(-3.0, 3.0)), 0, 179)
        hsv[..., 1] = np.clip(hsv[..., 1] * float(rng.uniform(0.84, 1.16)), 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] * float(rng.uniform(0.84, 1.16)), 0, 255)
    else:
        hsv[..., 1] = np.clip(hsv[..., 1] * float(rng.uniform(0.94, 1.06)), 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] * float(rng.uniform(0.94, 1.06)), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if rng.random() < (0.35 if strong else 0.15):
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.3, 1.0) if strong else rng.uniform(0.3, 0.6)))
    if rng.random() < (0.5 if strong else 0.2):
        sigma = float(rng.uniform(1.0, 4.0) if strong else rng.uniform(0.5, 1.5))
        out = np.clip(out.astype(np.float32) + rng.normal(0.0, sigma, out.shape), 0, 255).astype(np.uint8)
    if rng.random() < (0.6 if strong else 0.3):
        q = int(rng.integers(55, 96) if strong else rng.integers(75, 97))
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


def build_sources(bank_dirs: list[str] | None = None):
    """合并多个 find_bank，返回 (categories, by_cat)。

    categories 取所有项目 items.json + custom_items.json 的类别并集；
    同一张图片（按内容 md5 + 类别集合去重）只保留一次，避免两个项目重复计数。
    """
    bank_dirs = [Path(p) for p in (bank_dirs or DEFAULT_BANK_DIRS)]
    bank_dirs = [p for p in bank_dirs if p.exists()]
    cat_set = set()
    metas = []
    for bank in bank_dirs:
        data = json.load(open(bank / "items.json", encoding="utf-8"))
        cats0 = set(data.get("categories", {}).keys())
        custom_path = bank / "custom_items.json"
        cdata = json.load(open(custom_path, encoding="utf-8")) if custom_path.exists() else {}
        cats1 = set()
        for it in cdata.get("items", []):
            cats1.update(c for c in it.get("categories", []) if c)
        cat_set.update(cats0)
        cat_set.update(cats1)
        metas.append((bank, data, cdata))

    categories = sorted(cat_set)
    by_cat = {c: [] for c in categories}
    seen = set()
    hash_cache = {}

    def file_hash(path: Path) -> str:
        k = str(path)
        if k not in hash_cache:
            hash_cache[k] = hashlib.md5(path.read_bytes()).hexdigest()
        return hash_cache[k]

    def add_source(path: Path, item_cats, kind: str, group: str, primary_cat: str):
        cats = [c for c in item_cats if c in cat_set]
        if primary_cat not in cats or not path.exists():
            return
        im = imread(path)
        if im is None:
            return
        h = file_hash(path)
        key = (primary_cat, h, tuple(sorted(cats)))
        if key in seen:
            return
        seen.add(key)
        by_cat[primary_cat].append({
            "path": str(path), "cat": primary_cat, "cats": cats,
            "kind": kind, "group": group + ":" + h[:10],
        })

    for bank, data, cdata in metas:
        for it in data.get("items", []):
            cats = [c for c in it.get("categories", []) if c in cat_set]
            if not cats:
                continue
            path = bank / "icons" / str(it.get("file", ""))
            group = f"{bank.name}:official:{it.get('file', '')}"
            for cat in cats:
                add_source(path, cats, "official", group, cat)
        for it in cdata.get("items", []):
            cats = [c for c in it.get("categories", []) if c in cat_set]
            if not cats:
                continue
            path = bank / str(it.get("file", ""))
            group = f"{bank.name}:real:{it.get('file', '')}"
            for cat in cats:
                add_source(path, cats, "real", group, cat)
    return categories, by_cat


def split_sources(by_cat, rng: np.random.Generator):
    """按来源图标分组划分 train/val，避免同一图标既训又验。"""
    train_by_cat, val_by_cat = {}, {}
    for cat, arr in by_cat.items():
        arr = list(arr)
        rng.shuffle(arr)
        n = len(arr)
        n_val = 0 if n < 2 else (1 if n <= 4 else max(1, int(round(n * 0.15))))
        val_by_cat[cat] = arr[:n_val]
        train_by_cat[cat] = arr[n_val:]
    return train_by_cat, val_by_cat


def sample_from_source(src, rng: np.random.Generator, strong: bool) -> np.ndarray | None:
    im = imread(Path(src["path"]))
    if im is None:
        return None
    if src["kind"] == "official":
        base = official_to_tile(im, rng)
    else:
        if im.shape[:2] != (TILE_H, TILE_W):
            im = cv2.resize(im, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
        base = im
    return augment_tile(base, rng, strong=strong)


def build_samples(by_cat, cat_to_idx, rng, target_per_class=200, val_per_source=14, is_val=False):
    imgs, labels, primaries, src_counts = [], [], [], {}
    num_cls = len(cat_to_idx)
    for cat, arr in by_cat.items():
        if not arr:
            continue
        pidx = cat_to_idx[cat]
        reps = val_per_source if is_val else int(np.clip(round(target_per_class / max(1, len(arr))), 4, 80))
        src_counts[cat] = len(arr) * reps
        for s in arr:
            y = np.zeros(num_cls, np.float32)
            for c in s.get("cats", [s["cat"]]):
                if c in cat_to_idx:
                    y[cat_to_idx[c]] = 1.0
            for _ in range(reps):
                im = sample_from_source(s, rng, strong=not is_val)
                if im is not None:
                    imgs.append(im)
                    labels.append(y)
                    primaries.append(pidx)
    return imgs, np.stack(labels).astype(np.float32), np.asarray(primaries, np.int64), src_counts


class TileDataset(Dataset):
    def __init__(self, imgs, labels, primaries):
        self.imgs = imgs
        self.labels = labels
        self.primaries = primaries

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        im = cv2.resize(self.imgs[i], (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        im = (im - MEAN) / STD
        x = torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)))
        return x, torch.from_numpy(self.labels[i]), int(self.primaries[i])


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1, bias=False), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(96, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.25), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def evaluate(model, loader):
    model.eval()
    total, top1_ok = 0, 0
    cls_total, cls_pos_ok = {}, {}
    conf = {}
    with torch.no_grad():
        for x, y, primary in loader:
            prob = torch.sigmoid(model(x))
            pred = prob.argmax(1)
            pos = prob >= 0.5
            for i in range(len(primary)):
                yi = int(primary[i])
                pi = int(pred[i])
                total += 1
                cls_total[yi] = cls_total.get(yi, 0) + 1
                if float(y[i, pi]) >= 0.5:  # top1 落在任一真实类别即算对（多标签兼容）
                    top1_ok += 1
                if bool(pos[i, yi]):
                    cls_pos_ok[yi] = cls_pos_ok.get(yi, 0) + 1
                conf[(yi, pi)] = conf.get((yi, pi), 0) + 1
    top1 = top1_ok / max(1, total)
    per_cls = {yi: cls_pos_ok.get(yi, 0) / cls_total[yi] for yi in cls_total}
    return top1, per_cls, cls_total, conf


def top_confusions(conf, labels, k=12):
    rows = []
    for (yi, pi), n in conf.items():
        if yi != pi and n > 0:
            rows.append((n, labels[yi], labels[pi]))
    rows.sort(reverse=True)
    return [{"count": int(n), "true": t, "pred": p} for n, t, p in rows[:k]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--finetune-epochs", type=int, default=6)
    ap.add_argument("--target-per-class", type=int, default=200)
    ap.add_argument("--val-per-source", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--bank-dirs", nargs="+", default=None,
                    help="要合并训练的 find_bank 目录；默认帮派 + 师门两套")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads or min(12, os.cpu_count() or 4))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    categories, by_cat = build_sources(args.bank_dirs)
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    print(f"[data] 类别 {len(categories)}，来源图标 {sum(len(v) for v in by_cat.values())} 张")
    for c in categories:
        kinds = [s["kind"] for s in by_cat[c]]
        print(f"  {c}: {len(kinds)} (官方 {kinds.count('official')} / 实机 {kinds.count('real')})")

    rng = np.random.default_rng(args.seed)
    train_by_cat, val_by_cat = split_sources(by_cat, rng)
    tr_imgs, tr_y, tr_p, _ = build_samples(train_by_cat, cat_to_idx, rng,
                                            target_per_class=args.target_per_class, is_val=False)
    va_imgs, va_y, va_p, _ = build_samples(val_by_cat, cat_to_idx, rng,
                                            val_per_source=args.val_per_source, is_val=True)
    print(f"[data] 训练样本 {len(tr_y)}，验证样本 {len(va_y)}")
    if len(va_y) == 0:
        raise RuntimeError("没有验证集样本")

    # 保存 5x5 预览，便于人工确认合成质量
    try:
        n = min(25, len(tr_imgs))
        ids = np.linspace(0, len(tr_imgs) - 1, n, dtype=int)
        tiles = []
        for i in ids:
            im = tr_imgs[i].copy()
            cv2.putText(im, categories[int(tr_p[i])][:4], (2, 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.36, (0, 0, 0), 1, cv2.LINE_AA)
            tiles.append(im)
        while len(tiles) % 5:
            tiles.append(np.zeros((TILE_H, TILE_W, 3), np.uint8))
        rows = [np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]
        cv2.imencode(".png", np.vstack(rows))[1].tofile(str(OUT_DIR / "train_preview.png"))
    except Exception as e:
        print("[warn] preview:", e)

    tr_loader = DataLoader(TileDataset(tr_imgs, tr_y, tr_p), batch_size=args.batch_size,
                           shuffle=True, num_workers=0)
    va_loader = DataLoader(TileDataset(va_imgs, va_y, va_p), batch_size=128,
                           shuffle=False, num_workers=0)

    model = SmallCNN(len(categories))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    crit = nn.BCEWithLogitsLoss()

    best_acc, best_state, best_epoch = -1.0, None, 0
    t0 = time.time()
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for x, y, _ in tr_loader:
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * len(y)
        sched.step()
        top1, per_cls, cls_total, conf = evaluate(model, va_loader)
        history.append({"epoch": ep, "loss": round(loss_sum / max(1, len(tr_y)), 4),
                        "val_top1": round(top1, 4)})
        mark = ""
        if top1 > best_acc:
            best_acc = top1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = ep
            mark = " *best"
        print(f"[train] ep {ep:02d}/{args.epochs} loss={loss_sum/max(1,len(tr_y)):.4f} "
              f"val_top1={top1:.3f}{mark}", flush=True)

    model.load_state_dict(best_state)
    best_acc, per_cls, cls_total, conf = evaluate(model, va_loader)

    # 最终模型：把验证用来源图也并入训练集，在最优权重上小步微调，保证现有图片全部参与训练
    all_imgs, all_y, all_p, _ = build_samples(by_cat, cat_to_idx, rng,
                                              target_per_class=args.target_per_class, is_val=False)
    all_loader = DataLoader(TileDataset(all_imgs, all_y, all_p), batch_size=args.batch_size,
                            shuffle=True, num_workers=0)
    if args.finetune_epochs > 0:
        opt2 = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.25, weight_decay=1e-4)
        for ep in range(1, args.finetune_epochs + 1):
            model.train()
            loss_sum = 0.0
            for x, y, _ in all_loader:
                opt2.zero_grad(set_to_none=True)
                logits = model(x)
                loss = crit(logits, y)
                loss.backward()
                opt2.step()
                loss_sum += float(loss.item()) * len(y)
            print(f"[all] ep {ep:02d}/{args.finetune_epochs} loss={loss_sum/max(1,len(all_y)):.4f}", flush=True)

    torch.save({
        "model_state": model.state_dict(),
        "arch": "SmallCNN",
        "multi_label": True,
        "num_classes": len(categories),
        "categories": categories,
        "input_size": [IN_H, IN_W],
        "tile_size": [TILE_H, TILE_W],
        "mean": MEAN,
        "std": STD,
        "val_top1": float(best_acc),
    }, OUT_DIR / "find_cnn.pt")
    (OUT_DIR / "labels.json").write_text(json.dumps({
        "categories": categories,
        "cat_to_idx": cat_to_idx,
        "multi_label": True,
        "input_size": [IN_H, IN_W],
        "tile_size": [TILE_H, TILE_W],
        "mean": MEAN,
        "std": STD,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "bank_dirs": args.bank_dirs or DEFAULT_BANK_DIRS,
        "num_categories": len(categories),
        "source_counts": {c: len(by_cat[c]) for c in categories},
        "train_samples": int(len(tr_y)),
        "val_samples": int(len(va_y)),
        "final_all_samples": int(len(all_y)),
        "epochs": args.epochs,
        "finetune_epochs": args.finetune_epochs,
        "best_epoch": best_epoch,
        "val_top1": float(best_acc),
        "per_class_val_recall": {categories[i]: round(float(v), 4) for i, v in per_cls.items()},
        "per_class_val_n": {categories[i]: int(n) for i, n in cls_total.items()},
        "top_confusions": top_confusions(conf, categories, 12),
        "history": history,
        "model_path": str(OUT_DIR / "find_cnn.pt"),
    }
    (OUT_DIR / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    print(f"[done] best val top1={best_acc:.3f} best_ep={best_epoch} elapsed={time.time()-t0:.1f}s")
    print(f"[model] {OUT_DIR / 'find_cnn.pt'}")


if __name__ == "__main__":
    main()
