# -*- coding: utf-8 -*-
"""梦幻口袋版 · 帮派任务助手 · OCR 工具（RapidOCR 单例，局部窄带识别）。"""
from __future__ import annotations

import os
import re

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("ORT_NUM_THREADS", "2")

import numpy as np

_ocr = None


def get_ocr():
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    return _ocr


def norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s or "")).strip()


def ocr_strip(img: np.ndarray, y0: int, y1: int, max_side: int = 736):
    """OCR 纵向窄带 img[y0:y1, :]，返回 [(norm_text, cx, cy, score)]，坐标为整帧客户区坐标。"""
    if img is None or img.size == 0:
        return []
    h = img.shape[0]
    y0 = max(0, int(y0))
    y1 = min(h, int(y1))
    crop = img[y0:y1, :]
    if crop.size == 0:
        return []
    ocr = get_ocr()
    td = ocr.text_det
    old_lt, old_ls = td.limit_type, td.limit_side_len
    try:
        td.limit_type = "max"
        td.limit_side_len = int(max_side)
        res, _ = ocr(crop, use_cls=False)
    finally:
        td.limit_type, td.limit_side_len = old_lt, old_ls
    out = []
    for box, text, score in (res or []):
        xs = [p[0] for p in box]
        ys = [p[1] + y0 for p in box]
        s = norm(text)
        if not s:
            continue
        out.append((s, int((min(xs) + max(xs)) / 2), int((min(ys) + max(ys)) / 2), float(score)))
    out.sort(key=lambda it: (it[2], it[1]))
    return out
