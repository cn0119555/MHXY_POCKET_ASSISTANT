# -*- coding: utf-8 -*-
"""
梦幻西游（MuMu 模拟器）拼图小游戏 · 识别 + 求解 + 归位模块
=======================================================

流程：
  1. detect_puzzle(img)  模板匹配顶部「拼图」标题横幅，判断是否弹出拼图弹窗。
  2. extract_tiles(img)  按标定的 2×2 四格裁出四块碎片。
  3. solve(tiles)        求解归位布局：
       · 主路径：基准库对照——把当前四块与库存完成态做彩色三通道 NCC，
         枚举 24 种指派，取总分最高且领先次优套足够余量的一套。
       · 兜底：库未命中时按边缘相容性纯枚举 24 排列，仅输出低置信候选。
  4. swap_plan(cur, goal) 由当前布局推出最少交换动作序列。

坐标约定：所有格子框 / 中心均为「客户区相对坐标」（左上角 0,0），
回放/实时操作时再叠加客户区原点映射到屏幕坐标。

依赖：cv2、numpy（与既有项目一致）。

注意（实测回测，见 README）：这套半背景卡通头像的纯无参照枚举不可靠，
边缘色差 / 梯度连续 / SIFT-ORB 特征点邻接在历史 5 局上均未把正确布局排到第 1；
自动点击只应在基准库命中时进行，枚举兜底只出候选。
"""
from __future__ import annotations

import os
import itertools
import cv2
import numpy as np

# ----------------------------------------------------------------------------
# 标定：2×2 四格框（客户区相对坐标，基于 387×728 客户区实测）
# 格子编号：0 左上 / 1 右上 / 2 左下 / 3 右下
# ----------------------------------------------------------------------------
CELL_BOXES = [
    (62, 277, 189, 436),    # 0 左上
    (192, 277, 319, 436),   # 1 右上
    (62, 444, 189, 603),    # 2 左下
    (192, 444, 319, 603),   # 3 右下
]
CELL_CENTERS = [
    ((b[0] + b[2]) // 2, (b[1] + b[3]) // 2) for b in CELL_BOXES
]

_TPL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "puzzle_tpl_title.png")
_MATCH_THRESH = 0.80

# 基准图样库目录
BANK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "puzzle_bank")
# 库匹配 NCC 总分阈值；低于视为未命中，不套用布局
BANK_NCC_THRESH = 2.85
# 最优套领先次优套的最小余量；两套接近时判未命中，防止跨图样误匹配
BANK_MARGIN = 0.50

# 兜底枚举代价参数
_BAND = 3
_GRAD_LAMBDA = 0.2
_H_PAIRS = [(0, 1), (2, 3)]
_V_PAIRS = [(0, 2), (1, 3)]


# ----------------------------------------------------------------------------
# 检测
# ----------------------------------------------------------------------------
def _load_template():
    if not os.path.exists(_TPL_PATH):
        return None
    return cv2.imread(_TPL_PATH)


def detect_puzzle(img: np.ndarray, thresh: float = _MATCH_THRESH):
    """判断 img 是否为拼图弹窗。返回 (是否命中, 匹配分数, 模板位置)。"""
    tpl = _load_template()
    if tpl is None or img is None:
        return False, 0.0, (0, 0)
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, mloc = cv2.minMaxLoc(res)
    return bool(mx >= thresh), float(mx), tuple(mloc)


# ----------------------------------------------------------------------------
# 碎片裁剪
# ----------------------------------------------------------------------------
def extract_tiles(img: np.ndarray, inner: int = 5):
    """按四格框裁出四块碎片。inner 去掉内侧边框像素。返回 list[4]。"""
    tiles = []
    for x1, y1, x2, y2 in CELL_BOXES:
        x1 += inner
        y1 += inner
        x2 -= inner
        y2 -= inner
        if img is None or x2 <= x1 or y2 <= y1:
            tiles.append(None)
            continue
        tiles.append(img[y1:y2, x1:x2].copy())
    return tiles


# ----------------------------------------------------------------------------
# 留白几何求解（纯图像规则，不依赖样本库）
# 碎片块真实几何（客户区坐标，实测）：每块 123×110，在格内贴顶或贴底放置
# 规律（已用老虎/白熊/龙完整图 + 全部历史帧回测）：
#   · 完整画面左上、右上角是留白 → 上边留白 ≥60% 的两块 = 上排
#   · 每块左/右留白不等 → 留白多的一侧朝外（左排块左边留白多，右排块右边留白多）
#   · 靠近画面中心点的角基本有图像（内容角朝向中心）
# ----------------------------------------------------------------------------
_PIECE_BG = np.array([253, 221, 211], np.float32)   # 格子/画面底色（BGR）
PIECE_SLOTS = [
    (65, 277, 437),    # 0 左上格
    (193, 277, 437),   # 1 右上格
    (65, 440, 600),    # 2 左下格
    (193, 440, 600),   # 3 右下格
]
PIECE_W, PIECE_H = 123, 110
LAYOUT_TOP_BLANK = 0.60     # 上边留白 ≥ 此值 → 上排
LAYOUT_LR_MARGIN = 0.05     # 左/右留白差低于此值视为左右判不准


def _content_mask(img):
    return (np.abs(img.astype(np.float32) - _PIECE_BG).max(axis=2) > 14)


def extract_pieces(img, inner: int = 0):
    """按真实几何裁出 4 块碎片块（123×110，自动判定贴顶/贴底）。"""
    m = _content_mask(img)
    pieces = []
    for cx0, sy0, sy1 in PIECE_SLOTS:
        sub = m[sy0:sy1, cx0:cx0 + PIECE_W]
        rows = np.where(sub.sum(axis=1) > 10)[0]
        if len(rows) == 0:
            pieces.append(None)
            continue
        r0, r1 = int(rows[0]) + sy0, int(rows[-1]) + sy0
        y_top, y_bot = sy0 + 1, sy1 - PIECE_H
        fit_top = min(r1, y_top + PIECE_H) - max(r0, y_top)
        fit_bot = min(r1, y_bot + PIECE_H) - max(r0, y_bot)
        y0 = y_top if fit_top >= fit_bot else y_bot
        pieces.append(img[y0:y0 + PIECE_H, cx0:cx0 + PIECE_W].copy())
    return pieces


def _blank_mask(p):
    return np.abs(p.astype(np.float32) - _PIECE_BG).max(axis=2) < 24


def piece_edges(p):
    """返回 (上, 下, 左, 右) 四条边的留白率（各取 12px 带）。"""
    b = _blank_mask(p)
    return (float(b[:12].mean()), float(b[-12:].mean()),
            float(b[:, :12].mean()), float(b[:, -12:].mean()))


def predict_position(p):
    """按留白规则判该块应处的格位 0..3（0左上 1右上 2左下 3右下）；判不准返回 None。"""
    up, _dn, lf, rt = piece_edges(p)
    if abs(lf - rt) < LAYOUT_LR_MARGIN:
        return None
    row = 0 if up >= LAYOUT_TOP_BLANK else 1
    col = 0 if lf > rt else 1
    return row * 2 + col


def solve_layout(img):
    """纯留白几何求解。四块各判位置且构成一一对应才返回，否则 None。

    返回与 match_bank 同口径的 dict：{"goal": {格位: 块序号}, ...}。
    """
    pieces = extract_pieces(img)
    if any(p is None for p in pieces):
        return None
    preds = [predict_position(p) for p in pieces]
    if any(x is None for x in preds) or sorted(preds) != [0, 1, 2, 3]:
        return None
    goal = {pos: idx for idx, pos in enumerate(preds)}
    return {"goal": goal, "source": "layout", "name": "留白布局",
            "score": 1.0, "confidence": 1.0}


def register_from_layout(img: np.ndarray, name: str | None = None):
    """留白几何解出后，把正确布局的四块直接录入基准库（免人工审核）。

    返回入库名；解不出/块不全返回 None。
    """
    lay = solve_layout(img)
    if lay is None:
        return None
    tiles = extract_tiles(img)
    if any(t is None for t in tiles):
        return None
    ordered = [tiles[lay["goal"][pos]] for pos in range(4)]   # 按正确位置排好
    if name is None:
        import time as _time
        name = "auto_" + _time.strftime("%m%d_%H%M%S")
    if not register_bank(name, ordered, {0: 0, 1: 1, 2: 2, 3: 3}):
        return None
    return name


# ----------------------------------------------------------------------------
# 基准库：彩色三通道 NCC 指派
# ----------------------------------------------------------------------------
def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    """归一化互相关（彩色三通道，缩放到 100×100），越大越相似。"""
    a = cv2.resize(a, (100, 100)).astype(np.float32)
    b = cv2.resize(b, (100, 100)).astype(np.float32)
    vals = []
    for ch in range(3):
        ca = a[:, :, ch]
        cb = b[:, :, ch]
        ca = (ca - ca.mean()) / (ca.std() + 1e-6)
        cb = (cb - cb.mean()) / (cb.std() + 1e-6)
        vals.append(float((ca * cb).mean()))
    return sum(vals) / 3


def register_bank(name: str, tiles: list, goal: dict) -> bool:
    """把一套完成态碎片 + 正确布局录入基准库。"""
    if any(t is None for t in tiles):
        return False
    d = os.path.join(BANK_DIR, name)
    os.makedirs(d, exist_ok=True)
    for i, t in enumerate(tiles):
        cv2.imwrite(os.path.join(d, f"base_{i}.png"), t)
    import json
    with open(os.path.join(d, "layout.json"), "w", encoding="utf-8") as f:
        json.dump({"goal": {str(k): v for k, v in goal.items()}}, f, ensure_ascii=False)
    maybe_reload_bank(force=True)
    return True


def load_bank() -> list:
    """读取基准库，返回 [{name, tiles, goal}, ...]。"""
    import json
    bank = []
    if not os.path.isdir(BANK_DIR):
        return bank
    for name in sorted(os.listdir(BANK_DIR)):
        d = os.path.join(BANK_DIR, name)
        if not os.path.isdir(d):
            continue
        tiles = []
        ok = True
        for i in range(4):
            p = os.path.join(d, f"base_{i}.png")
            if not os.path.exists(p):
                ok = False
                break
            tiles.append(cv2.imread(p))
        if not ok:
            continue
        goal = {0: 0, 1: 1, 2: 2, 3: 3}
        lj = os.path.join(d, "layout.json")
        if os.path.exists(lj):
            data = json.load(open(lj, encoding="utf-8"))
            goal = {int(k): int(v) for k, v in data["goal"].items()}
        bank.append({"name": name, "tiles": tiles, "goal": goal})
    return bank


# ----------------------------------------------------------------------------
# 基准库内存缓存 + 预归一化向量矩阵比对（单次 ~3ms，替代每次读盘与 864 次 _ncc）
# ----------------------------------------------------------------------------
_BANK_CACHE: list | None = None
_BANK_SIG = None
_PERMS = list(itertools.permutations(range(4)))


def _norm_vec(t: np.ndarray) -> np.ndarray:
    """与 _ncc 完全等价的归一化展开向量（长 30000，除以 10000 点积即单通道均值口径）。"""
    a = cv2.resize(t, (100, 100)).astype(np.float32)
    res = []
    for ch in range(3):
        c = a[:, :, ch]
        c = (c - c.mean()) / (c.std() + 1e-6)
        res.append(c.reshape(-1))
    # 不归一化缩放，后面矩阵点积除以 30000 即为 3 通道平均 NCC
    return np.concatenate(res)


def _bank_signature():
    if not os.path.isdir(BANK_DIR):
        return None
    sig = []
    for name in sorted(os.listdir(BANK_DIR)):
        d = os.path.join(BANK_DIR, name)
        if os.path.isdir(d):
            try:
                sig.append((name, os.path.getmtime(d),
                            max((os.path.getmtime(os.path.join(d, f)) for f in os.listdir(d)
                                 if f.endswith((".png", ".json"))), default=0)))
            except OSError:
                pass
    return tuple(sig)


def _build_bank_matrices(bank: list):
    mats = []
    for e in bank:
        try:
            mats.append((e["name"], np.stack([_norm_vec(x) for x in e["tiles"]])))
        except Exception:
            continue
    return mats


def reload_bank_cache():
    """强制重载基准库缓存（自学习入库新套后调用）。"""
    global _BANK_CACHE, _BANK_SIG, _BANK_MATS
    _BANK_CACHE = load_bank()
    _BANK_SIG = _bank_signature()
    _BANK_MATS = _build_bank_matrices(_BANK_CACHE)
    return _BANK_CACHE


_BANK_MATS = None


def maybe_reload_bank(force: bool = False):
    global _BANK_SIG
    sig = _bank_signature()
    if force or _BANK_CACHE is None or _BANK_MATS is None or sig != _BANK_SIG:
        return reload_bank_cache()
    return _BANK_CACHE


def _assign_bank(tiles: list, base: list):
    """枚举 24 种指派，返回 (goal{cell:tile}, 总分 NCC) 最优。"""
    best_score, best_layout = -1e9, None
    for perm in itertools.permutations(range(4)):
        score = sum(_ncc(tiles[perm[c]], base[c]) for c in range(4))
        if score > best_score:
            best_score, best_layout = score, list(perm)
    goal = {cell: tile for cell, tile in enumerate(best_layout)}
    return goal, best_score


def match_bank(tiles: list):
    """在基准库中匹配当前四块。返回 {goal, score, name} 或 None。

    选总分最高的一套；要求总分 ≥ 阈值，且领先次优套至少 BANK_MARGIN。
    两套分数接近时判未命中，避免跨图样勉强匹配导致错误布局。
    默认走内存预归一化矩阵（毫秒级），结果与 _assign_bank 一致。
    """
    if len(tiles) != 4 or any(t is None for t in tiles):
        return None
    maybe_reload_bank()
    if _BANK_CACHE is None or not _BANK_MATS:
        return None
    tv = np.stack([_norm_vec(t) for t in tiles])
    scored = []
    for name, B in _BANK_MATS:
        M = (tv @ B.T) / 30000.0  # (4当前格, 4标准位置)，3通道平均NCC
        sc = [float(M[p[0], 0] + M[p[1], 1] + M[p[2], 2] + M[p[3], 3]) for p in _PERMS]
        bi = int(np.argmax(sc))
        p = _PERMS[bi]
        scored.append({"goal": {0: p[0], 1: p[1], 2: p[2], 3: p[3]},
                       "score": sc[bi], "name": name})
    scored.sort(key=lambda x: -x["score"])
    best = scored[0]
    if best["score"] < BANK_NCC_THRESH:
        return None
    if len(scored) >= 2 and (best["score"] - scored[1]["score"]) < BANK_MARGIN:
        return None
    return best


# ----------------------------------------------------------------------------
# 兜底：纯枚举边缘相容性（低置信候选，不用于自动点击）
# ----------------------------------------------------------------------------
def _lab_norm(tiles: list) -> list:
    labs = [cv2.cvtColor(t, cv2.COLOR_BGR2LAB).astype(np.float32) for t in tiles]
    pix = np.concatenate([l.reshape(-1, 3) for l in labs], axis=0)
    std = pix.std(axis=0) + 1e-6
    std = std / std[0]
    return [(l / std).astype(np.float32) for l in labs]


def _bg_mask(tile: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)
    return (hsv[:, :, 1] < 60) & (hsv[:, :, 2] > 150)


def _edge_lr(a, b, ma, mb):
    n = min(a.shape[0], b.shape[0])
    d = a[:n, -_BAND:, :] - b[:n, :_BAND, :]
    keep = ~(ma[:n, -_BAND:] & mb[:n, :_BAND])
    if keep.sum() == 0:
        return 1e4
    return float((d[keep] * d[keep]).mean())


def _edge_tb(a, b, ma, mb):
    n = min(a.shape[1], b.shape[1])
    d = a[-_BAND:, :n, :] - b[:_BAND, :n, :]
    keep = ~(ma[-_BAND:, :n] & mb[:_BAND, :n])
    if keep.sum() == 0:
        return 1e4
    return float((d[keep] * d[keep]).mean())


def _grad(a, b, direction):
    gxa, gya = cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1)
    gxb, gyb = cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1)
    if direction == "lr":
        n = min(gxa.shape[0], gxb.shape[0])
        va = np.stack([gxa[:n, -1], gya[:n, -1]], 1)
        vb = np.stack([gxb[:n, 0], gyb[:n, 0]], 1)
    else:
        n = min(gxa.shape[1], gxb.shape[1])
        va = np.stack([gxa[-1, :n], gya[-1, :n]], 1)
        vb = np.stack([gxb[0, :n], gyb[0, :n]], 1)
    na = np.linalg.norm(va, axis=1) + 1e-6
    nb = np.linalg.norm(vb, axis=1) + 1e-6
    cos = (va * vb).sum(1) / (na * nb)
    return 1 - float(cos.mean())


def _layout_cost(layout, labs, masks):
    c = 0.0
    for x, y in _H_PAIRS:
        c += _edge_lr(labs[layout[x]], labs[layout[y]], masks[layout[x]], masks[layout[y]])
        c += _GRAD_LAMBDA * _grad(labs[layout[x]], labs[layout[y]], "lr")
    for x, y in _V_PAIRS:
        c += _edge_tb(labs[layout[x]], labs[layout[y]], masks[layout[x]], masks[layout[y]])
        c += _GRAD_LAMBDA * _grad(labs[layout[x]], labs[layout[y]], "tb")
    return c


def _solve_enum(tiles: list) -> dict:
    labs = _lab_norm(tiles)
    masks = [_bg_mask(t) for t in tiles]
    scored = []
    for perm in itertools.permutations(range(4)):
        scored.append((_layout_cost(list(perm), labs, masks), list(perm)))
    scored.sort(key=lambda x: x[0])
    best_cost, best_layout = scored[0]
    second_cost = scored[1][0] if len(scored) > 1 else best_cost + 1.0
    confidence = float((second_cost - best_cost) / (second_cost + 1e-6))
    goal = {cell: tile for cell, tile in enumerate(best_layout)}
    return {"goal": goal, "cost": best_cost, "confidence": confidence,
            "scores": scored}


# ----------------------------------------------------------------------------
# 求解入口
# ----------------------------------------------------------------------------
def solve(tiles: list) -> dict:
    """求解归位布局。

    先基准库对照；库未命中回退纯枚举兜底（低置信）。

    返回:
        {
          "goal": {cell: tile},
          "source": "bank" | "enum",
          "score": float,          # 库匹配总分 / 枚举总代价
          "confidence": float,     # 枚举兜底的最优-次优差距；库命中为 1.0
          "scores": [...],
          "name": str | None,      # 命中的基准套名
        }
    """
    valid = [i for i, t in enumerate(tiles) if t is not None]
    if len(valid) != 4:
        raise ValueError(f"碎片数量不完整: {len(valid)}/4")

    bank_res = match_bank(tiles)
    if bank_res:
        return {"goal": bank_res["goal"], "source": "bank",
                "score": bank_res["score"], "confidence": 1.0,
                "scores": [], "name": bank_res["name"]}

    res = _solve_enum(tiles)
    res["source"] = "enum"
    res["name"] = None
    res["score"] = res.get("cost")
    return res


# ----------------------------------------------------------------------------
# 交换计划
# ----------------------------------------------------------------------------
def swap_plan(cur: dict, goal: dict) -> list:
    """由当前布局 cur {cell: tile} 推交换动作序列。

    返回 [(from_cell, to_cell), ...]，按顺序执行即可归位。
    按置换循环逐个归位，已就位块不再被换走，步数最少。
    """
    cur = dict(cur)
    plan = []
    for cell in range(4):
        if cur[cell] == goal[cell]:
            continue
        from_cell = next(c for c, t in cur.items() if t == goal[cell])
        plan.append((from_cell, cell))
        cur[from_cell], cur[cell] = cur[cell], cur[from_cell]
    return plan


def layout_from_tiles() -> dict:
    return {cell: cell for cell in range(4)}


# ----------------------------------------------------------------------------
# 便捷：从帧图一步得到归位方案
# ----------------------------------------------------------------------------
def solve_image(img: np.ndarray):
    """对单帧拼图弹窗求解：学过的（基准库命中）直接解，未命中再走留白几何，最后枚举。"""
    tiles = extract_tiles(img)
    if all(t is not None for t in tiles):
        bank_res = match_bank(tiles)
        if bank_res is not None:
            return {"goal": bank_res["goal"], "source": "bank",
                    "score": bank_res["score"], "confidence": 1.0,
                    "scores": [], "name": bank_res["name"]}
    lay = solve_layout(img)
    if lay is not None:
        return lay
    if any(t is None for t in tiles):
        return None
    return solve(tiles)


def plan_from_image(img: np.ndarray):
    """检测 + 裁剪 + 求解 + 生成交换计划。"""
    detected, score, _ = detect_puzzle(img)
    tiles = extract_tiles(img)
    if not detected or any(t is None for t in tiles):
        return {"detected": detected, "detect_score": score, "tiles": tiles,
                "goal": None, "source": None, "score_solve": None,
                "cost": None, "confidence": None, "plan": []}
    bank_res = match_bank(tiles)
    res = bank_res if bank_res is not None else (solve_layout(img) or solve(tiles))
    if bank_res is not None:
        res = dict(res)
        res.setdefault("source", "bank")
        res.setdefault("confidence", 1.0)
    plan = swap_plan(layout_from_tiles(), res["goal"])
    return {"detected": True, "detect_score": score, "tiles": tiles,
            "goal": res["goal"], "source": res["source"],
            "score_solve": res.get("score"), "cost": res.get("cost"),
            "confidence": res["confidence"], "name": res.get("name"),
            "plan": plan}
