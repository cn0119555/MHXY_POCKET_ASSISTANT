# -*- coding: utf-8 -*-
"""
梦幻西游（MuMu 模拟器）弹窗底部红色按钮检测模块
=====================================================

规则：在弹窗底部按钮带内，按玫红 / 红色底色的连通块定位红色按钮，
返回每个按钮的包围盒与中心（客户区相对坐标）。不区分按钮文字，
见红色按钮即返回（调用方决定点击策略）。

覆盖弹窗类型（历史录制帧观测）：
  · 两按钮：蓝「返回三界」+ 红「领取任务」
  · 三按钮：蓝「取消」+ 两个红地名按钮（长寿村 / 傲来国，左右位置会换）
  · 提示弹窗：全宽红按钮「好的，再见」

依赖：cv2、numpy。
"""
from __future__ import annotations

import cv2
import numpy as np

# 底部按钮带 ROI（客户区相对坐标，基于 387×728 客户区实测）
# 红按钮用宽带：详情类弹窗按钮会下移到 y649–692，需覆盖到 700。
RED_BAND_BOX = (0, 600, 387, 700)
# 蓝按钮用窄带：游戏主色调为蓝紫，放宽到 700 会把大面积蓝紫背景误判成按钮；
# 全宽奖励弹窗蓝按钮在 y605–650 区间，窄带足够。
BLUE_BAND_BOX = (0, 600, 387, 650)

# 红色 / 玫红底色 HSV 区间（OpenCV H:0-179）
# 任务确认弹窗的暗红按钮 V 偏低（约 40–64），S/V 下限放宽以便检出；
# 主界面红色装饰像素少、形不成 MIN_AREA 长条连通块，不会误纳。
_RED_LOW1 = (0, 60, 40)
_RED_HIGH1 = (12, 255, 255)
_RED_LOW2 = (160, 60, 40)
_RED_HIGH2 = (179, 255, 255)

# 蓝色底色 HSV 区间（实测全宽蓝按钮 H 103–116）
_BLUE_LOW = (95, 80, 80)
_BLUE_HIGH = (125, 255, 255)

# 按钮最小面积（像素），排除小红点 / 装饰
MIN_AREA = 1200

# 真弹窗按钮为横向长条：最小宽 / 高 / 宽高比，排除底部导航方形角标、圆标
MIN_W = 80
MIN_H = 30
MIN_AR = 2.0

# 闭运算核：填平白字 / 描边在红底上造成的镂空
_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))


def _red_mask(roi: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, _RED_LOW1, _RED_HIGH1)
    m2 = cv2.inRange(hsv, _RED_LOW2, _RED_HIGH2)
    mask = m1 | m2
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _CLOSE_KERNEL)


def _blue_mask(roi: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _BLUE_LOW, _BLUE_HIGH)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _CLOSE_KERNEL)


def _detect(roi: np.ndarray, mask: np.ndarray, off_x: int, off_y: int) -> list:
    """按长条过滤提取连通块，返回按钮 dict 列表（带 ROI 偏移）。"""
    num, _, stats, cent = cv2.connectedComponentsWithStats(mask)
    buttons = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < MIN_AREA or w < MIN_W or h < MIN_H or w / h < MIN_AR:
            continue
        buttons.append({
            "box": (off_x + int(x), off_y + int(y),
                    off_x + int(x + w), off_y + int(y + h)),
            "center": (off_x + float(cent[i][0]), off_y + float(cent[i][1])),
            "area": int(area),
        })
    buttons.sort(key=lambda b: b["center"][0])
    return buttons


def _detect_color(img: np.ndarray, mask_fn, band: tuple) -> list:
    if img is None:
        return []
    x1, y1, x2, y2 = band
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return []
    return _detect(roi, mask_fn(roi), x1, y1)


def detect_red_buttons(img: np.ndarray) -> list:
    """检测底部按钮带内的红色按钮。

    返回 list[dict]，按中心 x 从左到右排序：
        {
          "box": (x1, y1, x2, y2),   # 客户区相对坐标
          "center": (cx, cy),         # 按钮中心，客户区相对坐标
          "area": int,
        }
    无红色按钮返回空 list。
    """
    return _detect_color(img, _red_mask, RED_BAND_BOX)


def detect_blue_buttons(img: np.ndarray) -> list:
    """检测底部按钮带内的蓝色按钮，结构同 detect_red_buttons。"""
    return _detect_color(img, _blue_mask, BLUE_BAND_BOX)


def has_red_button(img: np.ndarray) -> bool:
    """底部按钮带内是否检测到红色按钮。"""
    return len(detect_red_buttons(img)) > 0


def has_blue_button(img: np.ndarray) -> bool:
    """底部按钮带内是否检测到蓝色按钮。"""
    return len(detect_blue_buttons(img)) > 0
