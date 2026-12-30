# -*- coding: utf-8 -*-
"""
梦幻西游（MuMu 模拟器）「找东西」小游戏 · 采集切图框架
=========================================================

流程：
  1. detect_panel(img)  标题横幅模板匹配，判断是否弹出「找东西」面板。
  2. read_target(img)   RapidOCR 读目标条，解析目标类别 / 需找数量 / 当前计数。
  3. grid_cells(img)   按标定网格切出完整可见格的图标（5 列 × 6 行，共 30 格）。
  4. save_samples(...)  把格图按目标类别存入样本目录，供后续模板库 / 分类模型使用。

识别：用「前景掩码 + 颜色指纹」（HSV 色相/饱和度加权直方图 + Lab 色度直方图，
旋转无关）与 find_bank/ 图标库按目标类别打分，score_cells() 返回每格得分；
自动点击执行入口见 find_runner.py。

坐标约定：客户区相对坐标（左上角 0,0）。依赖：cv2、numpy、rapidocr-onnxruntime。
"""
from __future__ import annotations

import json
import os
import re
import threading
# 兜底限制数值计算库线程数（onnxruntime / OpenMP），需在加载推理库前设置
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("ORT_NUM_THREADS", "2")
import cv2
import numpy as np

# ----------------------------------------------------------------------------
# 网格标定（客户区相对坐标，基于 387×728 客户区实测）
# ----------------------------------------------------------------------------
COLS = 5                 # 列数
X0 = 25                  # 网格左边界
CW = 67                  # 单列宽
INNER = 4                # 切图内缩，去掉格子边框
# 纵向：面板可上下滚动（每轮位置不同），行高约 67，按帧内实际行带动态检测。
ROW_TOP, ROW_BOTTOM = 246, 640
ROW_LAST_BOTTOM = 637    # 最后一行无下间隙时的截止线
ROW_MIN_H = 48           # 可视高度不足视为被裁切行，跳过

# 标题横幅模板（「找东西」蓝底白字横幅）
_TPL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "find_tpl_title.png")
_PANEL_THRESH = 0.80

# 目标条下方的绿色进度条是找东西面板专属特征（主界面无亮绿长条）。
# 标题横幅模板在师门任务蓝紫横幅上会误匹配，故以绿进度条为主判据。
_PROGRESS_Y = (220, 250)
_GREEN_LOW = (35, 100, 120)
_GREEN_HIGH = (85, 255, 255)
_MIN_GREEN_PX = 2200

# 目标条 OCR 纵向区间（客户区 y）
_TARGET_Y = (185, 205)

# 样本根目录
SAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "find_samples")

# 分类台账（按 OCR 目标条归档；类别数量不限，新类别自动建条）
LEDGER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "find_ledger.json")

# 图标库目录（由 build_find_bank.py 生成）
BANK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "find_bank")

# 各类别识别阈值：目标类别最高分低于阈值时不点击（宁可漏点，不盲点）
# 精魄灵石只有 3 个水晶模板，灵石 1.0 / 光芒石簇 0.81，故阈值单独抬高。
CATEGORY_THRESHOLD = {"精魄灵石": 0.88}
DEFAULT_THRESHOLD = 0.55

# 类别别名归一表：OCR 把同一物品写成不同叫法时，统一映射到标准名。
# 后续录制积累到新别名，往这里补即可；未登记的类别原样保留。
_CATEGORY_ALIAS = {
    # 例："一级药": "一级药品",
}

_INVALID = re.compile(r'[\\/:*?"<>|\s]+')

_ocr = None


def _get_ocr():
    """RapidOCR 惰性单例（初始化较慢，复用同一实例）。

    限制 onnxruntime 线程数（intra 2 / inter 1），避免批量 OCR 短时打满多核 CPU。
    """
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    return _ocr


# ----------------------------------------------------------------------------
# 弹窗检测
# ----------------------------------------------------------------------------
def _load_template():
    if not os.path.exists(_TPL_PATH):
        return None
    return cv2.imread(_TPL_PATH)


def _green_progress_px(img: np.ndarray) -> int:
    """统计目标条下方绿色进度条的像素数。"""
    y1, y2 = _PROGRESS_Y
    band = img[y1:y2, :, :]
    if band.size == 0:
        return 0
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _GREEN_LOW, _GREEN_HIGH)
    return int((mask > 0).sum())


_TITLE_THRESH = 0.90      # 「找东西」标题横幅模板阈值（真面板实测 0.99+，师门任务页地图误报 0.68~0.86）


def detect_panel(img: np.ndarray, thresh: float = _PANEL_THRESH):
    """判断是否为「找东西」面板：绿进度条像素 >= `_MIN_GREEN_PX` 且「找东西」标题横幅模板 >= 0.90。

    只靠绿条会把师门任务页（地图绿树/绿山）误判成找东西面板，所以要求标题横幅同时命中。
    返回 (是否命中, 绿条像素数, 标题横幅中心)；模板分仅留作兼容。
    """
    if img is None:
        return False, 0.0, (0, 0)
    green = _green_progress_px(img)
    if green < _MIN_GREEN_PX:
        return False, green, (0, 0)
    tpl = _load_template()
    if tpl is None or img.shape[0] < tpl.shape[0] or img.shape[1] < tpl.shape[1]:
        return False, green, (0, 0)
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    if mx < _TITLE_THRESH:
        return False, green, (0, 0)
    return True, green, (int(loc[0] + tpl.shape[1] // 2), int(loc[1] + tpl.shape[0] // 2))


# ----------------------------------------------------------------------------
# 目标读取（OCR）
# ----------------------------------------------------------------------------
def sanitize_category(text: str) -> str:
    """清洗 OCR 目标文字，用作目录名。"""
    text = _INVALID.sub("_", text.strip())
    return text.strip("_") or "unknown"


def normalize_category(text: str) -> str:
    """类别名归一：清洗残留 ×/X/x/数量尾巴，再按别名表映射到标准名。

    类别数量不限，未登记的写法原样保留。
    """
    if not text:
        return ""
    t = sanitize_category(text)
    # 去掉 OCR 漏切时残留在类别尾部的 数量标记（X2 / ×2 / x2 等）
    t = re.sub(r"[Xx×]\d+\s*$", "", t).strip("_")
    return _CATEGORY_ALIAS.get(t, t)


def read_target(img: np.ndarray) -> dict:
    """整帧 OCR 解析目标条。

    返回:
        {
          "category": str,     # 目标类别（已清洗，可作目录名）
          "raw": str,          # 原始目标条文字
          "need": int | None,  # 需找数量（× 后数字）
          "count": str,        # 当前计数原文，如 "0/2"
        }
    """
    empty = {"category": "", "raw": "", "need": None, "count": ""}
    if img is None:
        return empty
    res, _ = _get_ocr()(img)
    if not res:
        return empty

    target_text, count_text = "", ""
    for box, text, _score in res:
        y = box[0][1]
        if not (_TARGET_Y[0] <= y <= _TARGET_Y[1]):
            continue
        if "/" in text:
            count_text = text
        elif "请找到" in text or "×" in text:
            target_text = text

    raw = target_text.replace("请找到", "").strip()
    need = None
    category = raw
    # OCR 可能把「×」识别成 X / x，统一按分隔符切类别与数量
    m_split = re.split(r"[×Xx]", raw, maxsplit=1)
    if len(m_split) == 2:
        category, need_s = m_split[0].strip(), m_split[1]
        m = re.search(r"\d+", need_s)
        need = int(m.group()) if m else None
    return {"category": normalize_category(category), "raw": raw,
            "need": need, "count": count_text}


# 标题与计数的固定位置小框（客户区坐标），仅跑 text_rec 不走全屏 det，单次 ~40ms
_REC_TITLE_BOX = (24, 191, 245, 217)
_REC_COUNT_BOX = (286, 193, 322, 216)


def count_strip(img: np.ndarray) -> np.ndarray:
    """计数条像素小条，供零成本判断计数是否变化（变化时才重跑 text_rec）。"""
    if img is None:
        return np.zeros((23, 36, 3), dtype=np.uint8)
    x1, y1, x2, y2 = _REC_COUNT_BOX
    return img[y1:y2, x1:x2]


def read_target_fast(img: np.ndarray) -> dict:
    """快速读取找东西目标类别与计数：固定小框只跑识别模型 text_rec（不做文字检测）。

    返回与 read_target 相同结构；解析失败字段为空/None，调用方须自行判空。
    """
    empty = {"category": "", "raw": "", "need": None, "count": ""}
    if img is None or img.size == 0:
        return empty
    try:
        x1, y1, x2, y2 = _REC_TITLE_BOX
        t_crop = img[y1:y2, x1:x2]
        a1, b1, a2, b2 = _REC_COUNT_BOX
        c_crop = img[b1:b2, a1:a2]
        out, _ = _get_ocr().text_rec([t_crop, c_crop])
        texts = [o[0] if o else "" for o in (out or [])]
        title = texts[0] if texts else ""
        cnt_raw = (texts[1] if len(texts) > 1 else "").strip()
    except Exception:
        return empty

    raw = title.replace("请找到", "").strip()
    need = None
    category = raw
    m_split = re.split(r"[×Xx]", raw, maxsplit=1)
    if len(m_split) == 2:
        category, need_s = m_split[0].strip(), m_split[1]
        m = re.search(r"\d+", need_s)
        need = int(m.group()) if m else None

    # 计数容错常见误识字符后提取 a/b
    cnt_clean = cnt_raw.replace(" ", "").replace("O", "0").replace("o", "0").replace("l", "1")
    mc = re.search(r"(\d+)\s*/\s*(\d+)", cnt_clean)
    count_text = f"{mc.group(1)}/{mc.group(2)}" if mc else ""
    return {"category": normalize_category(category), "raw": raw,
            "need": need, "count": count_text}


# ----------------------------------------------------------------------------
# 网格切格（行位置动态检测：面板可上下滚动）
# ----------------------------------------------------------------------------
def detect_rows(img: np.ndarray) -> list:
    """检测当前帧网格里完整可见的行带 [(y1, y2), ...]（含边界像素）。

    面板会上下滚动/洗牌，固定 Y0 会切歪，故按格子底色（浅蓝白渐变）
    的逐行占比找出行间缝隙带，再取相邻缝隙之间高度足够的行。
    """
    if img is None or img.ndim != 3:
        return []
    a = img.astype(np.int16)
    b, g, r = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    tilebg = ((np.abs(b - 253) < 14) & (np.abs(g - 222) < 16)
              & (np.abs(r - 210) < 16))
    frac = tilebg[:, 30:355].mean(axis=1)
    runs = []
    prev = False
    for y in range(ROW_TOP, min(ROW_BOTTOM, img.shape[0])):
        low = frac[y] < 0.04
        if low and not prev:
            s = y
        if not low and prev and (y - s) >= 3:
            runs.append((s, y - 1))
        prev = low
    rows = []
    for i, (_s, e) in enumerate(runs):
        y1 = e + 1
        y2 = runs[i + 1][0] - 1 if i + 1 < len(runs) else ROW_LAST_BOTTOM
        if y2 - y1 + 1 >= ROW_MIN_H:
            rows.append((y1, y2))
    return rows


def grid_cells(img: np.ndarray, inner: int = INNER) -> list:
    """切出当前帧所有完整可见格的图标。

    返回 list[dict]，按行优先序号：
        {index, row, col, box:(x1,y1,x2,y2), center:(cx,cy), tile: ndarray}
    行号是「当前帧可见行」的序号，会随面板滚动变化，点击请用 center。
    """
    cells = []
    if img is None:
        return cells
    for r, (y1, y2) in enumerate(detect_rows(img)):
        for c in range(COLS):
            x1 = X0 + c * CW + inner
            y1i = y1 + inner
            x2 = X0 + (c + 1) * CW - inner
            y2i = y2 - inner
            if x2 <= x1 or y2i <= y1i:
                continue
            cells.append({
                "index": r * COLS + c,
                "row": r,
                "col": c,
                "box": (x1, y1i, x2, y2i),
                "center": (X0 + c * CW + CW // 2, (y1 + y2) // 2),
                "tile": img[y1i:y2i, x1:x2].copy(),
            })
    return cells


def cell_at(img: np.ndarray, x: int, y: int):
    """按客户区坐标找所在格（用于把点击事件映射回格）。返回 cell dict 或 None。"""
    for cell in grid_cells(img):
        x1, y1, x2, y2 = cell["box"]
        if x1 - INNER <= x <= x2 + INNER and y1 - INNER <= y <= y2 + INNER:
            return cell
    return None


# ----------------------------------------------------------------------------
# 样本入库
# ----------------------------------------------------------------------------
def _write_png(path: str, tile: np.ndarray) -> bool:
    """写 PNG；OpenCV imwrite 对中文路径会乱码，改走 imencode + Python 写文件。"""
    ok, buf = cv2.imencode(".png", tile)
    if not ok:
        return False
    with open(path, "wb") as f:
        f.write(buf.tobytes())
    return True


def save_samples(img: np.ndarray, category: str, frame_id: str,
                 samples_dir: str = SAMPLES_DIR) -> list:
    """把一局网格格图按类别存入 samples/<category>/。

    文件名：<frame_id>_<idx>.png。返回写入的格图路径列表。
    """
    if not category:
        return []
    out_dir = os.path.join(samples_dir, category)
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for cell in grid_cells(img):
        path = os.path.join(out_dir, f"{frame_id}_{cell['index']:02d}.png")
        if _write_png(path, cell["tile"]):
            paths.append(path)
    return paths


# ----------------------------------------------------------------------------
# 分类台账（按 OCR 目标条归档；类别数量不限）
# ----------------------------------------------------------------------------
def load_ledger(path: str = LEDGER_PATH) -> dict:
    """读取分类台账；文件缺失或损坏时返回空台账。"""
    empty = {"by_category": {}, "sessions": {}}
    if not os.path.exists(path):
        return empty
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("by_category", {})
        data.setdefault("sessions", {})
        return data
    except Exception:
        return empty


def save_ledger(ledger: dict, path: str = LEDGER_PATH) -> None:
    """写分类台账（UTF-8，中文不转义）。"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ledger, f, ensure_ascii=False, indent=1)


def record_frame(ledger: dict, session: str, fno: int, category: str,
                 need: int | None, count: str) -> None:
    """把一帧登记进台账；同会话同帧号覆盖更新，类别自动建条。"""
    if not category:
        return
    sess_list = ledger["sessions"].setdefault(session, [])
    # 同帧号去重覆盖
    sess_list[:] = [x for x in sess_list if x["fno"] != fno]
    sess_list.append({"fno": fno, "category": category,
                      "need": need, "count": count})
    by = ledger["by_category"].setdefault(category, [])
    by[:] = [x for x in by if not (x["session"] == session and x["fno"] == fno)]
    by.append({"session": session, "fno": fno, "count": count})


# ----------------------------------------------------------------------------
# 图标识别（目标类别打分）
# ----------------------------------------------------------------------------
# 思路：图标在格子里会被随机旋转 0/90/180°，但配色不变；因此用「前景像素的
# HSV 色相/饱和度加权直方图 + Lab 色度直方图」做旋转无关的颜色指纹，与图标库
# 里每个物品比对（直方图交集，0~1）。官方图标库按分类整理在 find_bank/。
_BANK = None
_FEAT_CACHE = {}

# 找物品 23 类多标签 CNN（可选，模型不存在时自动退回颜色指纹）
_CNN = {"loaded": False, "model": None, "categories": [], "cat_to_idx": {},
        "mean": 0.5, "std": 0.25, "in_w": 64, "in_h": 56, "cache": {}}
_CNN_LOCK = threading.Lock()


def _tile_mask(tile: np.ndarray) -> np.ndarray:
    """格子图标前景掩码：格底是浅蓝渐变，按颜色把浅蓝背景剔掉。"""
    a = tile.astype(np.int16)
    b, g, r = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    bg = (b > 220) & (g > 190) & (r > 175) & (b - r > 15)
    m = (~bg).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def icon_mask(img: np.ndarray) -> np.ndarray:
    """官方图标前景掩码：以边框主色为背景，按色差抠前景。"""
    a = img.astype(np.int16)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(border, axis=0)
    d = np.abs(a - bg).sum(axis=2)
    m = (d > 40).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def color_feat(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """颜色指纹：HSV 色相(18)+饱和度(8) 加权直方图，拼接 Lab(a,b) 直方图。

    两部分各自归一化；比对时按 0.8/0.2 加权做直方图交集。
    维度 26 + 144 = 170。
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    m = mask > 0
    if int(m.sum()) < 8:
        return np.zeros(170, np.float32)
    h, s, v = hsv[:, :, 0][m], hsv[:, :, 1][m], hsv[:, :, 2][m]
    w = (s / 255.0) * (v / 255.0) + 0.05
    hh, _ = np.histogram(h, bins=18, range=(0, 180), weights=w)
    hs, _ = np.histogram(s, bins=8, range=(0, 256), weights=w)
    a = np.concatenate([hh, hs])
    a = a / (a.sum() + 1e-6)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
    b = cv2.calcHist([lab], [1, 2], mask, [12, 12], [0, 256, 0, 256]).flatten()
    b = b / (b.sum() + 1e-6)
    return np.concatenate([a, b]).astype(np.float32)


def tile_feat(tile: np.ndarray) -> np.ndarray:
    """格图颜色指纹（带缓存：同一格反复打分不重复算）。"""
    key = (tile.shape, hash(tile.tobytes()))
    f = _FEAT_CACHE.get(key)
    if f is None:
        f = color_feat(tile, _tile_mask(tile))
        if len(_FEAT_CACHE) > 4000:
            _FEAT_CACHE.clear()
        _FEAT_CACHE[key] = f
    return f


def already_marked(tile: np.ndarray) -> bool:
    """该格是否已被点中并盖上“灰底+亮绿大勾”标记。

    同时要求内部大面积变暗与亮绿勾像素数，避免把深灰色石板/深色武器误判成已打勾。
    在 2800 个 0/2 未点击格子上实测误报为 0。
    """
    h, w = tile.shape[:2]
    inn = tile[int(h * 0.12):int(h * 0.88), int(w * 0.12):int(w * 0.88)]
    if inn.size == 0:
        return False
    hsv = cv2.cvtColor(inn, cv2.COLOR_BGR2HSV)
    lime = int((cv2.inRange(hsv, (47, 140, 160), (62, 255, 255)) > 0).sum())
    grey = float((hsv[:, :, 2] < 135).mean())
    return lime >= 45 and grey >= 0.45


def load_bank() -> dict:
    """加载图标库（items.json + features.npz），返回:
    {
      "categories": {类别: [物品名, ...]},
      "items": [{"name", "categories", "file"}, ...],
      "names": [物品名...],
      "feats": ndarray(N,170),
      "cat_idx": {类别: [行号, ...]},
    }
    """
    global _BANK
    if _BANK is not None:
        return _BANK
    bank = {"categories": {}, "items": [], "names": [], "feats": None, "cat_idx": {}}
    items_path = os.path.join(BANK_DIR, "items.json")
    feat_path = os.path.join(BANK_DIR, "features.npz")
    if not os.path.exists(items_path) or not os.path.exists(feat_path):
        _BANK = bank
        return bank
    data = json.load(open(items_path, encoding="utf-8"))
    bank["categories"] = {k: list(v) for k, v in data.get("categories", {}).items()}
    bank["items"] = list(data.get("items", []))
    z = np.load(feat_path, allow_pickle=True)
    bank["names"] = [str(x) for x in z["names"]]
    bank["feats"] = z["feats"].astype(np.float32)

    # 合并实机学习来的补充模板副表（不修改官方 items.json / features.npz）
    custom_path = os.path.join(BANK_DIR, "custom_items.json")
    if os.path.exists(custom_path):
        try:
            cdata = json.load(open(custom_path, encoding="utf-8"))
            cfeats = []
            cnames = []
            for it in cdata.get("items", []):
                nm = str(it.get("name", ""))
                fp = os.path.join(BANK_DIR, it.get("file", ""))
                if not nm or nm in bank["names"] or not os.path.exists(fp):
                    continue
                im = cv2.imdecode(np.fromfile(fp, dtype=np.uint8), cv2.IMREAD_COLOR)
                if im is None:
                    continue
                if it.get("feat_kind", "tile") == "tile":
                    f = color_feat(im, _tile_mask(im))
                else:
                    f = color_feat(im, icon_mask(im))
                cfeats.append(f)
                cnames.append(nm)
                cats = it.get("categories", [])
                it2 = dict(it)
                bank["items"].append(it2)
                for cat in cats:
                    lst = bank["categories"].setdefault(cat, [])
                    if nm not in lst:
                        lst.append(nm)
            if cfeats:
                bank["names"].extend(cnames)
                bank["feats"] = np.vstack([bank["feats"], np.array(cfeats, dtype=np.float32)])
        except Exception:
            pass

    name_idx = {}
    for i, n in enumerate(bank["names"]):
        name_idx.setdefault(n, i)
    for cat, names in bank["categories"].items():
        idx = [name_idx[n] for n in names if n in name_idx]
        if idx:
            bank["cat_idx"][cat] = idx
    _BANK = bank
    return bank


def resolve_category(name: str) -> str:
    """把 OCR 读到的类别名对齐到图标库里的标准类别名。

    精确命中优先；否则尝试去空格/包含关系（如 OCR 漏字「一级药」→「一级药品」）。
    """
    bank = load_bank()
    cats = list(bank["cat_idx"].keys())
    if not name:
        return ""
    if name in bank["cat_idx"]:
        return name
    t = name.replace(" ", "")
    for c in cats:
        if c.replace(" ", "") == t:
            return c
    cand = [c for c in cats if c in t or t in c]
    if len(cand) == 1:
        return cand[0]
    return name


def _cell_scores(feat: np.ndarray, bank: dict) -> np.ndarray:
    """一个格子的颜色指纹对库内所有物品的相似度（0~1）。

    相似度 = 0.8 * HSV 直方图交集 + 0.2 * Lab 直方图交集。
    """
    feats = bank["feats"]
    a, b = feat[:26], feat[26:]
    fa, fb = feats[:, :26], feats[:, 26:]
    inter_a = 1.0 - 0.5 * np.abs(fa - a[None, :]).sum(axis=1)
    inter_b = 1.0 - 0.5 * np.abs(fb - b[None, :]).sum(axis=1)
    return 0.8 * inter_a + 0.2 * inter_b


def _load_find_cnn():
    """懒加载 find_cnn/out/find_cnn.pt；缺失或环境异常时返回 None（退回旧颜色匹配）。"""
    if _CNN["loaded"]:
        return _CNN["model"]
    with _CNN_LOCK:
        if _CNN["loaded"]:
            return _CNN["model"]
        _CNN["loaded"] = True
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "find_cnn", "out", "find_cnn.pt")
        if not os.path.exists(model_path):
            return None
        try:
            import torch
            from find_cnn.train_find_cnn import SmallCNN
            torch.set_num_threads(min(4, os.cpu_count() or 2))
            ck = torch.load(model_path, map_location="cpu", weights_only=False)
            categories = list(ck.get("categories", []))
            if not categories:
                return None
            model = SmallCNN(len(categories))
            model.load_state_dict(ck["model_state"])
            model.eval()
            in_h, in_w = ck.get("input_size", [56, 64])
            _CNN.update({
                "model": model,
                "categories": categories,
                "cat_to_idx": {c: i for i, c in enumerate(categories)},
                "mean": float(ck.get("mean", 0.5)),
                "std": float(ck.get("std", 0.25)),
                "in_w": int(in_w),
                "in_h": int(in_h),
            })
            with torch.no_grad():
                model(torch.zeros(1, 3, int(in_h), int(in_w)))
        except Exception:
            _CNN["model"] = None
        return _CNN["model"]


def warmup_find_cnn() -> None:
    """启动时后台预热 CNN，避免第一次进找东西面板时卡在 torch 导入。"""
    if _CNN["loaded"]:
        return
    threading.Thread(target=_load_find_cnn, name="find-cnn-warmup", daemon=True).start()


def cnn_category_probs(tiles: list) -> np.ndarray | None:
    """对一组格子批量预测 23 类多标签概率，返回 (N, 23) 的 sigmoid 概率。"""
    model = _load_find_cnn()
    if model is None or not tiles:
        return None
    try:
        import torch
        cache = _CNN["cache"]
        out = [None] * len(tiles)
        todo, keys = [], []
        for i, tile in enumerate(tiles):
            key = (tile.shape, hash(tile.tobytes()))
            p = cache.get(key)
            if p is not None:
                out[i] = p
            else:
                todo.append(tile)
                keys.append((i, key))
        if todo:
            xs = []
            for tile in todo:
                im = cv2.resize(tile, (_CNN["in_w"], _CNN["in_h"]),
                                interpolation=cv2.INTER_LINEAR)
                im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                im = (im - _CNN["mean"]) / _CNN["std"]
                xs.append(np.ascontiguousarray(im.transpose(2, 0, 1)))
            with torch.no_grad():
                probs = torch.sigmoid(model(torch.from_numpy(np.stack(xs)))).cpu().numpy()
            for (i, key), p in zip(keys, probs):
                out[i] = p
                cache[key] = p
                if len(cache) > 4000:
                    cache.clear()
        return np.stack(out).astype(np.float32)
    except Exception:
        return None


def score_cells(img: np.ndarray, category: str, cells: list | None = None, skip_marked: bool = True) -> list:
    """按目标类别给当前帧所有格子打分，返回按得分降序的列表。

    每项: {index, row, col, center, box, score, name, cnn_score, color_score}
      score = max(CNN 目标类别概率, 颜色指纹相似度)（0~1）
      name  = 颜色指纹最像的目标类别物品名
    skip_marked=True（默认）时自动排除已经盖上灰底绿勾的已点中格，避免重复点击。
    类别未收录 / 没有图标库时返回 []。
    """
    bank = load_bank()
    cat = resolve_category(category)
    idx = bank["cat_idx"].get(cat)
    if not idx or bank["feats"] is None:
        return []
    if cells is None:
        cells = grid_cells(img)
    valid = [c for c in cells if not (skip_marked and already_marked(c["tile"]))]
    if not valid:
        return []
    cnn_p = cnn_category_probs([c["tile"] for c in valid])
    cnn_ci = _CNN["cat_to_idx"].get(cat) if cnn_p is not None else None
    out = []
    for j, c in enumerate(valid):
        f = tile_feat(c["tile"])
        sc = _cell_scores(f, bank)
        best_i = max(idx, key=lambda k: float(sc[k]))
        color_score = float(sc[best_i])
        c_score = float(cnn_p[j, cnn_ci]) if (cnn_p is not None and cnn_ci is not None) else 0.0
        out.append({
            "index": c["index"], "row": c["row"], "col": c["col"],
            "center": c["center"], "box": c["box"],
            "score": max(color_score, c_score),
            "name": bank["names"][best_i],
            "cnn_score": c_score,
            "color_score": color_score,
        })
    out.sort(key=lambda r: -r["score"])
    return out


def category_threshold(category: str) -> float:
    """该类别允许自动点击的最低分。"""
    return CATEGORY_THRESHOLD.get(resolve_category(category), DEFAULT_THRESHOLD)


def parse_count(count_text: str):
    """解析 OCR 计数 "1/2" -> (1, 2)；失败返回 (None, None)。"""
    m = re.search(r"(\d+)\s*/\s*(\d+)", count_text or "")
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))
