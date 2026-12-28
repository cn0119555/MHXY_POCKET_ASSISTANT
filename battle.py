# -*- coding: utf-8 -*-
"""
战斗画面识别锚点模块
====================

用于在录制抓帧时识别「战斗 / 战斗加载」画面，这类画面对自动化留存价值低，
可跳过不落盘。双锚点（任一命中即判为战斗）：

  锚点 A 顶部回合横幅：横幅右侧固定的「回合」二字（回合数字会变，故不取数字位）。
  锚点 B 底部精灵头像：消息面板首位固定的红发精灵头像（覆盖横幅被遮罩的加载过渡帧）。

锚点模板与位置窗口均基于 387×728 客户区实测标定；分辨率 / 窗口尺寸变化时需重标。

依赖：cv2、numpy。
"""
from __future__ import annotations

import os
import cv2
import numpy as np

_BASE = os.path.dirname(os.path.abspath(__file__))

# 模板图（从标定战斗帧裁出）
_TPL_ROUND = os.path.join(_BASE, "battle_tpl_round.png")   # 「回合」二字
_TPL_ELF = os.path.join(_BASE, "battle_tpl_elf.png")       # 精灵头像

# 模板左上角允许搜索的位置窗口（客户区坐标，x1,x2,y1,y2）
_WIN_ROUND = (110, 270, 38, 82)    # 顶部居中回合横幅
_WIN_ELF = (80, 160, 385, 455)     # 底部面板首位头像

# 命中阈值。离线扫描：非战斗 round ≤ 0.50、elf ≤ 0.56；战斗 round ≥ 0.91、elf = 1.0。
# 中间留空，阈值取下压区间中部即可留足余量。
TH_ROUND = 0.70
TH_ELF = 0.75


def _load(path: str):
    if not os.path.exists(path):
        return None
    return cv2.imread(path)


def _best_in_window(tpl: np.ndarray, img: np.ndarray, win) -> float:
    """在位置窗口内取模板匹配最高分；模板缺失返回 0.0。"""
    if tpl is None or img is None:
        return 0.0
    X1, X2, Y1, Y2 = win
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    sub = res[Y1:Y2, X1:X2]
    _, mx, _, _ = cv2.minMaxLoc(sub)
    return float(mx)


def detect_bgr(img: np.ndarray) -> dict:
    """对 BGR 帧图判定是否为战斗画面。

    返回 dict:
        is_battle   是否判为战斗
        score_round 顶部横幅锚点分数
        score_elf   头像锚点分数
        source      命中锚点: 'round' / 'elf' / 'both' / None
    """
    tpl_round = _load(_TPL_ROUND)
    tpl_elf = _load(_TPL_ELF)
    sr = _best_in_window(tpl_round, img, _WIN_ROUND)
    se = _best_in_window(tpl_elf, img, _WIN_ELF)

    hit_r = sr >= TH_ROUND
    hit_e = se >= TH_ELF
    if hit_r and hit_e:
        source = "both"
    elif hit_r:
        source = "round"
    elif hit_e:
        source = "elf"
    else:
        source = None

    return {"is_battle": hit_r or hit_e, "score_round": round(sr, 3),
            "score_elf": round(se, 3), "source": source}


def detect_bgra(w: int, h: int, bgra: bytes) -> dict:
    """对 recorder 抓帧的 BGRA bytes 判定，内部转 BGR 后复用 detect_bgr。"""
    arr = np.frombuffer(bgra, dtype=np.uint8).reshape(h, w, 4)
    bgr = arr[:, :, :3][:, :, ::-1].copy()
    return detect_bgr(bgr)
