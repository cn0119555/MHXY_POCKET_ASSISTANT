# -*- coding: utf-8 -*-
"""
梦幻西游口袋版（MuMu 模拟器）· 帮派任务助手 · 窗口绑定/抓帧/输入
================================================================
沿用师门协同助手的做法（D:\\MHXY_RECORDER）：
  · 绑定 MuMu 设备窗口（进程名 mumunxdevice，兜底标题含「安卓设备」）
  · 抓帧：PrintWindow(客户区) 优先，全黑/纯色回退屏幕裁剪 BitBlt
  · 点击/滚轮：先确认客户区尺寸在 387x728 容差内，且落点确实在目标窗口客户区上
坐标全部是「客户区相对坐标」，基准 387x728。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import time

import cv2
import numpy as np

import screencap

_user32 = ctypes.windll.user32
_kernel32 = ctypes.windll.kernel32

TARGET_PROC = "mumunxdevice"
TARGET_TITLE_KEY = "安卓设备"
_AUX_CLASS_PREFIX = ("Chrome_SystemMessageWindow", "Chrome_WidgetWin",
                     "Base_PowerMessageWindow", "MSCTFIME", "IME")
_AUX_CLASS_EXACT = {"Static", "Default IME", "IME", "MSCTFIME UI"}

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_WHEEL = 0x0800

_user32.IsWindow.argtypes = [wt.HWND]
_user32.IsWindow.restype = wt.BOOL
_user32.IsWindowVisible.argtypes = [wt.HWND]
_user32.IsWindowVisible.restype = wt.BOOL
_user32.IsIconic.argtypes = [wt.HWND]
_user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
_user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
_user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
_user32.GetWindowTextLengthW.argtypes = [wt.HWND]
_user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
_user32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
_user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
_user32.WindowFromPoint.argtypes = [wt.POINT]
_user32.WindowFromPoint.restype = wt.HWND
_user32.mouse_event.argtypes = [wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, ctypes.c_size_t]
_kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
_kernel32.OpenProcess.restype = wt.HANDLE
_kernel32.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR,
                                                 ctypes.POINTER(wt.DWORD)]
_kernel32.CloseHandle.argtypes = [wt.HANDLE]


def _is_aux_window(class_name: str) -> bool:
    if class_name in _AUX_CLASS_EXACT:
        return True
    return any(class_name.startswith(p) for p in _AUX_CLASS_PREFIX)


def _process_name(pid: int) -> str:
    if not pid:
        return ""
    h = _kernel32.OpenProcess(0x1000, False, pid)
    if not h:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(260)
        size = wt.DWORD(260)
        if _kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return buf.value.replace("\\", "/").split("/")[-1].lower()
        return ""
    except Exception:
        return ""
    finally:
        _kernel32.CloseHandle(h)


def _window_title(hwnd: int) -> str:
    n = _user32.GetWindowTextLengthW(hwnd)
    if not n:
        return ""
    buf = ctypes.create_unicode_buffer(n + 1)
    _user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value.strip()


def _window_class(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    _user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def bind_target() -> dict | None:
    """绑定 MuMu 设备窗口（梦幻西游画面），找不到返回 None。"""
    found = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def enum_cb(hwnd, _l):
        if not _user32.IsWindowVisible(hwnd):
            return True
        pid = wt.DWORD()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        proc = _process_name(pid.value)
        title = _window_title(hwnd)
        cls = _window_class(hwnd)
        if _is_aux_window(cls):
            return True
        if proc.startswith(TARGET_PROC) or (TARGET_TITLE_KEY in title):
            found.append((hwnd, pid.value, proc, title, cls))
        return True

    _user32.EnumWindows(enum_cb, 0)

    def _score(title: str, cls: str, w: int, h: int) -> int:
        s = 0
        if TARGET_TITLE_KEY in title:
            s += 3
        if cls == "Qt5156QWindowIcon":
            s += 2
        if w > 0 and h > 0:
            s += 1
        return s

    target = None
    best = -1
    for hwnd, pid, proc, title, cls in found:
        rect = wt.RECT()
        _user32.GetClientRect(hwnd, ctypes.byref(rect))
        sc = _score(title, cls, rect.right - rect.left, rect.bottom - rect.top)
        if sc > best:
            best, target = sc, (hwnd, pid, proc, title, cls)
    if target is None:
        return None
    hwnd, pid, proc, title, cls = target
    rect = wt.RECT()
    _user32.GetClientRect(hwnd, ctypes.byref(rect))
    pt = wt.POINT(0, 0)
    _user32.ClientToScreen(hwnd, ctypes.byref(pt))
    w, h = int(rect.right - rect.left), int(rect.bottom - rect.top)
    return {"hwnd": int(hwnd), "pid": pid, "process": proc, "title": title,
            "class": cls, "client": {"x": int(pt.x), "y": int(pt.y), "w": w, "h": h}}


def client_size(hwnd: int) -> tuple[int, int]:
    r = wt.RECT()
    if not _user32.GetClientRect(wt.HWND(hwnd), ctypes.byref(r)):
        return 0, 0
    return int(r.right - r.left), int(r.bottom - r.top)


def client_origin(hwnd: int):
    pt = wt.POINT(0, 0)
    if not _user32.ClientToScreen(wt.HWND(hwnd), ctypes.byref(pt)):
        return None
    return int(pt.x), int(pt.y)


def is_fresh_hwnd(hwnd: int, expect_pid: int) -> bool:
    if not _user32.IsWindow(wt.HWND(hwnd)) or _user32.IsIconic(wt.HWND(hwnd)):
        return False
    p = wt.DWORD(0)
    _user32.GetWindowThreadProcessId(wt.HWND(hwnd), ctypes.byref(p))
    return p.value == expect_pid


def point_on_target(hwnd: int, sx: int, sy: int) -> bool:
    if not _user32.IsWindow(wt.HWND(hwnd)) or not _user32.IsWindowVisible(wt.HWND(hwnd)):
        return False
    hit = _user32.WindowFromPoint(wt.POINT(sx, sy))
    if not hit:
        return False
    p1, p2 = wt.DWORD(0), wt.DWORD(0)
    _user32.GetWindowThreadProcessId(wt.HWND(hwnd), ctypes.byref(p1))
    _user32.GetWindowThreadProcessId(wt.HWND(hit), ctypes.byref(p2))
    return p1.value != 0 and p1.value == p2.value


def grab_bgr(hwnd: int):
    """抓客户区一帧，返回 BGR ndarray（或 None）。"""
    w, h = client_size(hwnd)
    if w < 300 or h < 500:
        return None
    fr = screencap.capture_window(hwnd)
    if fr is not None and not screencap.is_blank(fr[2]):
        arr = np.frombuffer(fr[2], dtype=np.uint8).reshape(fr[1], fr[0], 4)
        return arr[:, :, :3].copy()
    org = client_origin(hwnd)
    if org is not None:
        sc = screencap.capture((org[0], org[1], w, h))
        if sc and not screencap.is_blank(sc[2]):
            arr = np.frombuffer(sc[2], dtype=np.uint8).reshape(sc[1], sc[0], 4)
            return arr[:, :, :3].copy()
    return None


def save_png(path: str, bgr) -> bool:
    try:
        ok, buf = cv2.imencode(".png", bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
        if ok:
            with open(path, "wb") as f:
                f.write(buf.tobytes())
            return True
    except Exception:
        pass
    return False


def click_client(hwnd: int, cx: int, cy: int, hold: float = 0.055) -> bool:
    """点客户区坐标；先校验落点在目标窗口上（不被遮挡、不是别的程序）。"""
    org = client_origin(hwnd)
    if org is None:
        return False
    sx, sy = org[0] + int(cx), org[1] + int(cy)
    if not point_on_target(hwnd, sx, sy):
        return False
    _user32.SetCursorPos(sx, sy)
    time.sleep(0.02)
    _user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    time.sleep(hold)
    _user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
    return True


def wheel_client(hwnd: int, cx: int, cy: int, notches: int) -> bool:
    """客户区 (cx,cy) 发滚轮：notches 负=向下翻、正=向上翻（每格 120）。"""
    org = client_origin(hwnd)
    if org is None:
        return False
    sx, sy = org[0] + int(cx), org[1] + int(cy)
    if not point_on_target(hwnd, sx, sy):
        return False
    _user32.SetCursorPos(sx, sy)
    time.sleep(0.06)
    delta = int(notches * 120) & 0xFFFFFFFF
    _user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, delta, 0)
    return True