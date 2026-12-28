"""屏幕捕获与像素读取（纯 ctypes 实现，无第三方依赖）。

capture() 用 BitBlt / StretchBlt 抓屏，GetDIBits 取出 32 位 BGRA 数据；
bgra_to_ppm() / bgra_to_png() 把图像转成 tkinter.PhotoImage 可直接显示的字节流。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import struct
import zlib

SRCCOPY = 0x00CC0020
BI_RGB = 0
DIB_RGB_COLORS = 0
PW_CLIENTONLY = 0x00000001
PW_RENDERFULLCONTENT = 0x00000002

_user32 = ctypes.windll.user32
_gdi32 = ctypes.windll.gdi32
_user32.PrintWindow.argtypes = [wt.HWND, wt.HDC, wt.UINT]
_user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
        ("biPlanes", wt.WORD), ("biBitCount", wt.WORD),
        ("biCompression", wt.DWORD), ("biSizeImage", wt.DWORD),
        ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG),
        ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD),
    ]


_gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
_gdi32.CreateCompatibleDC.restype = wt.HDC
_gdi32.CreateCompatibleBitmap.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int]
_gdi32.CreateCompatibleBitmap.restype = wt.HBITMAP
_gdi32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
_gdi32.SelectObject.restype = wt.HGDIOBJ
_gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
_gdi32.DeleteDC.argtypes = [wt.HDC]
_gdi32.BitBlt.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                          ctypes.c_int, wt.HDC, ctypes.c_int, ctypes.c_int, wt.DWORD]
_gdi32.StretchBlt.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, wt.HDC, ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, ctypes.c_int, wt.DWORD]
_gdi32.GetDIBits.argtypes = [wt.HDC, wt.HBITMAP, wt.UINT, wt.UINT, ctypes.c_void_p,
                             ctypes.POINTER(BITMAPINFOHEADER), wt.UINT]
_user32.ReleaseDC.argtypes = [wt.HWND, wt.HDC]


def capture(region, out_size=None):
    """截取屏幕区域。

    region:    (x, y, w, h) 源区域（屏幕坐标）
    out_size:  (w, h) 输出尺寸，None 表示原尺寸（内部用 StretchBlt 缩放）
    返回: (width, height, bgra_bytes) —— 每像素 4 字节，顺序 B,G,R,A
    """
    x, y, w, h = (int(v) for v in region)
    w, h = max(1, w), max(1, h)
    if out_size:
        ow, oh = max(1, int(out_size[0])), max(1, int(out_size[1]))
    else:
        ow, oh = w, h

    hdc_screen = _user32.GetDC(None)
    hdc_mem = _gdi32.CreateCompatibleDC(hdc_screen)
    try:
        bmp = _gdi32.CreateCompatibleBitmap(hdc_screen, ow, oh)
        try:
            _gdi32.SelectObject(hdc_mem, bmp)
            if (ow, oh) == (w, h):
                _gdi32.BitBlt(hdc_mem, 0, 0, w, h, hdc_screen, x, y, SRCCOPY)
            else:
                _gdi32.StretchBlt(hdc_mem, 0, 0, ow, oh, hdc_screen, x, y, w, h, SRCCOPY)
            bmi = BITMAPINFOHEADER()
            ctypes.memset(ctypes.byref(bmi), 0, ctypes.sizeof(bmi))
            bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmi.biWidth = ow
            bmi.biHeight = -oh          # 负值 = 自上而下
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = BI_RGB
            buf = ctypes.create_string_buffer(ow * oh * 4)
            _gdi32.GetDIBits(hdc_mem, bmp, 0, oh, buf, ctypes.byref(bmi), DIB_RGB_COLORS)
            return ow, oh, buf.raw
        finally:
            _gdi32.DeleteObject(bmp)
    finally:
        _gdi32.DeleteDC(hdc_mem)
        _user32.ReleaseDC(None, hdc_screen)


def capture_window(hwnd: int):
    """用 PrintWindow 直接抓取窗口客户区内容。

    与屏幕截图的区别：窗口被其它窗口遮挡、甚至不在前台时也能抓到
    （游戏多开、小号挂后台时靠它检测交易弹窗）。
    注意：部分用 DirectX 硬件渲染的程序抓出来是全黑的，
    调用方应配合 is_blank() 校验，失败再回退屏幕裁剪。

    返回 (w, h, bgra_bytes)；抓取失败返回 None。
    """
    if not hwnd or not _user32.IsWindow(hwnd):
        return None
    rect = wt.RECT()
    if not _user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    w = max(1, int(rect.right - rect.left))
    h = max(1, int(rect.bottom - rect.top))
    hdc_screen = _user32.GetDC(None)
    hdc_mem = _gdi32.CreateCompatibleDC(hdc_screen)
    try:
        bmp = _gdi32.CreateCompatibleBitmap(hdc_screen, w, h)
        try:
            _gdi32.SelectObject(hdc_mem, bmp)
            # 0x3 = PW_CLIENTONLY | PW_RENDERFULLCONTENT（Win8.1+ 可抓被遮挡窗口）
            ok = _user32.PrintWindow(hwnd, hdc_mem, PW_CLIENTONLY | PW_RENDERFULLCONTENT)
            if not ok:
                ok = _user32.PrintWindow(hwnd, hdc_mem, PW_CLIENTONLY)
            if not ok:
                return None
            bmi = BITMAPINFOHEADER()
            ctypes.memset(ctypes.byref(bmi), 0, ctypes.sizeof(bmi))
            bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmi.biWidth = w
            bmi.biHeight = -h              # 负值 = 自上而下
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = BI_RGB
            buf = ctypes.create_string_buffer(w * h * 4)
            _gdi32.GetDIBits(hdc_mem, bmp, 0, h, buf, ctypes.byref(bmi), DIB_RGB_COLORS)
            return w, h, buf.raw
        finally:
            _gdi32.DeleteObject(bmp)
    finally:
        _gdi32.DeleteDC(hdc_mem)
        _user32.ReleaseDC(None, hdc_screen)


def is_blank(data: bytes) -> bool:
    """抓图结果是否基本是纯色（PrintWindow 对硬件渲染窗口常抓到全黑/全白）。

    采样约 1024 个像素点：太稀会把「大面积纯色但有文字」的窗口
    （如记事本）误判成抓图失败，漏掉本该用直抓结果的窗口。
    """
    n = len(data)
    if n < 64:
        return True
    step = max(4, (n // 1024) // 4 * 4)   # 按像素对齐抽样
    first = bytes(data[0:4])
    for off in range(0, n, step):
        if bytes(data[off:off + 4]) != first:
            return False
    return True


def _bgra_to_rgb_bytes(w: int, h: int, data: bytes) -> bytearray:
    rgb = bytearray(w * h * 3)
    rgb[0::3] = data[2::4]   # R（BGRA 数据里 R 在第 3 个字节）
    rgb[1::3] = data[1::4]   # G
    rgb[2::3] = data[0::4]   # B（BGRA 数据里 B 在第 1 个字节）
    return rgb


def bgra_to_ppm(w: int, h: int, data: bytes) -> bytes:
    """BGRA 字节流转二进制 PPM（P6），tkinter.PhotoImage 可直接显示。"""
    return b"P6\n%d %d\n255\n" % (w, h) + bytes(_bgra_to_rgb_bytes(w, h, data))


def bgra_to_png(w: int, h: int, data: bytes) -> bytes:
    """BGRA 字节流转 PNG（zlib 压缩），作为 PPM 的兜底显示方案。"""
    rgb = _bgra_to_rgb_bytes(w, h, data)
    stride = w * 3
    raw = bytearray()
    for y in range(h):
        raw.append(0)  # filter type: None
        raw += rgb[y * stride:(y + 1) * stride]

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (struct.pack(">I", len(payload)) + tag + payload +
                struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 6))
    png += chunk(b"IEND", b"")
    return png
