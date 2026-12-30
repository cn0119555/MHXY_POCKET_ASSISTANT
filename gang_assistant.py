# -*- coding: utf-8 -*-
"""
梦幻西游口袋版 · 帮派任务助手（第一步）
=========================================
参照 D:\\MHXY_RECORDER 师门协同助手（coop_assistant.py）做法，同游戏 MuMu 口袋版：
  1. 在主页点底部「任务」导航进入任务面板；
  2. 在任务面板用鼠标滚轮滚动，OCR 文字识别找「帮派任务」卡片；
  3. 找到后点击该卡片标题进入帮派任务页；
  4. 照搬师门项目的红色按钮检测（dialog.detect_red_buttons）点红色「确定」；点完即停手。

安全策略：
  · 只动 MuMu 设备窗口（客户区必须在 387x728 容差内，落点必须真在窗口上）；
  · 找不到任务面板/找不到帮派任务/画面没反应 一律停手存现场图，绝不乱点；
  · 底部出现 取消/返回/休息/放弃 等按钮时绝不点；
  · 你在窗口上手动点鼠标时脚本自动让位 3 秒。

热键（GetAsyncKeyState 轮询，不装钩子）：
  F8  = 重新开始/重试这一轮（先回主页点任务→滚轮找帮派任务）
  F9  = 暂停/恢复自动点击
  END = 退出脚本

启动参数：
  --dry     只抓一帧做 OCR 诊断，不点击不滚轮
  --no-act  只观察不操作
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import hashlib
import json
import os
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import gang_window as gw
import gang_ocr
import dialog   # 从 D:\MHXY_RECORDER\dialog.py 原样复制：底部红色按钮 HSV 连通块检测
import battle   # 从 D:\MHXY_RECORDER\battle.py 原样复制：战斗画面双锚点模板识别
import puzzle   # 从 D:\MHXY_RECORDER\puzzle.py 复制：拼图基准库/留白几何求解 + 交换规划
import finditem  # 从 D:\MHXY_RECORDER\finditem.py 复制：找东西面板检测/OCR目标/网格切格/图标打分
import gang_learner  # 从用户手动点击会话学习找物品新外观（参照 coop_learner）

# ---------------- 坐标/参数（客户区基准 387x728，沿用师门助手实测值） ----------------
EXPECTED_CLIENT_SIZE = (387, 728)
CLIENT_SIZE_TOL = (12, 20)
NAV_TASK_POS = (233, 705)          # 底部导航「任务」兜底坐标（师门助手同款）
TASK_PANEL_STRIP = (110, 615)      # 任务面板 OCR 纵向区间
TASK_TITLE_Y = (112, 158)          # 左上「任务」标题纵向区间
CARD_Y = (160, 610)                # 卡片标题纵向区间
NAV_STRIP = (672, 728)             # 底部导航 OCR 区间
SCROLL_POS = (140, 410)            # 任务面板列表区滚动落点（面板中部，不压卡片标题也行）
SCROLL_NOTCHES = -3                # 每次向下滚 3 格
SCROLL_WAIT = 0.55                 # 滚完等画面稳定
MAX_SCROLLS = 14
SCROLL_TO_TOP_TIMES = 5            # 进面板先向上滚回顶部

PANEL_KEYWORDS = ("师门", "抓鬼", "副本", "修行", "帮派", "活动", "挑战",
                  "奇遇", "运镖", "挖宝", "任务链", "节日", "限时")
TARGET_KEYWORDS = ("帮派",)        # 目标：帮派任务
NAV_FORBID = ("取消", "返回", "休息", "放弃", "整理", "答题")
NAV_MARKERS = ("任务", "主页", "宝库", "背包", "队伍", "设置", "帮派", "好友", "技能")

VK_LBUTTON = 0x01
VK_F8 = 0x77
VK_F9 = 0x78
VK_END = 0x23

LOG_PATH = os.path.join(ROOT, "gang_assistant.log")
ACTIONS_LOG = os.path.join(ROOT, "gang_actions.jsonl")
MUTEX_NAME = "Global\\MHXY_GangAssistant_Mutex"
ERROR_ALREADY_EXISTS = 183

_k32 = ctypes.windll.kernel32
_user32 = ctypes.windll.user32
_user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
_user32.GetAsyncKeyState.restype = ctypes.c_short
_user32.GetCursorPos.argtypes = [ctypes.POINTER(wt.POINT)]
_user32.GetCursorPos.restype = wt.BOOL
_user32.ScreenToClient.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
_user32.ScreenToClient.restype = wt.BOOL
_user32.MoveWindow.argtypes = [wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.BOOL]
_user32.MoveWindow.restype = wt.BOOL
_user32.GetSystemMetrics.argtypes = [ctypes.c_int]
_user32.GetSystemMetrics.restype = ctypes.c_int


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def write_action(rec: dict) -> None:
    rec = dict(rec)
    rec["t"] = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    try:
        with open(ACTIONS_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


class GangAssistant:
    def __init__(self, act: bool = True):
        self.act_enabled = bool(act)
        self.quit_flag = False
        self.target = None
        self.hwnd = 0
        self.pid = 0
        self.stage = "nav"           # nav=去点任务面板 / task=面板内滚动找帮派 / confirm=点红色确定 / done=已停手
        self.attempt_nav = 0
        self.scrolls = 0
        self.scrolled_top = False
        self.stuck = 0
        self.last_sig = None
        self.done_reason = ""
        self._stop_sig = None
        self._stop_ts = 0.0
        self._resume_n = 0
        self._resume_log_ts = 0.0
        self.mutex = None
        self.confirm_enter_ts = 0.0
        self._confirm_wait_log = 0.0
        self.last_action_ts = 0.0
        self._last_red_click_ts = 0.0
        self._red_last_key = None
        self._red_same = 0
        self._red_last_sig = None
        self._red_fail = 0
        self.task_card_clicks = 0
        self.in_battle = False
        self._battle_log_ts = 0.0
        # 拼图（参照 D:\MHXY_RECORDER 的 coop_assistant.handle_puzzle / SampleSession）
        self.in_puzzle = False
        self.puz = self._new_puz()
        self._puz_rec = None          # 本次拼图的存帧目录/索引
        # 猜图（中心剪影 vs 下方 4 个选项剪影，纯形状比对，不存图样模板）
        self.in_guess = False
        self._guess_rec = None
        self._guess_start = 0.0
        self._guess_confirmed = False
        self._guess_bank = self._guess_load_bank()
        self._guess_pending = None    # 本次点击的 (中心剪影, 选项剪影)，绿勾确认后入模板库
        # 找东西（参照 D:\MHXY_RECORDER 的 coop_assistant.handle_find）
        self.in_find = False
        self.find = self._new_find()
        self._find_rec = None
        self._find_click_fail = 0
        self._last_score_compute = 0.0
        self._retry_click_ts = 0.0
        self._retry_tries = 0
        self._retry_scene = None

        self.ignore_input_until = 0.0
        self.user_busy_until = 0.0
        self.lbtn_prev = False
        self.f8_prev = False
        self.f9_prev = False
        self.end_prev = False
        self._last_wait_log = 0.0
        self.nav_click_ts = 0.0       # 最近一次点底部「任务」的时间（加载宽限）
        self._clicked_task = False

    # ---------------- 安全/窗口 ----------------
    def reset_round(self) -> None:
        self.stage = "nav"
        self.attempt_nav = 0
        self.scrolls = 0
        self.scrolled_top = False
        self.stuck = 0
        self.last_sig = None
        self.done_reason = ""
        self._clicked_task = False
        self.nav_click_ts = 0.0
        self.confirm_enter_ts = 0.0
        self.last_action_ts = 0.0
        self._last_red_click_ts = 0.0
        self._red_last_key = None
        self._red_same = 0
        self._red_last_sig = None
        self._red_fail = 0
        self.task_card_clicks = 0
        self.in_battle = False
        self._battle_log_ts = 0.0
        self.in_puzzle = False
        self.puz = self._new_puz()
        self._puz_rec = None
        self.in_guess = False
        self._guess_rec = None
        self._guess_start = 0.0
        self._guess_confirmed = False
        self._guess_pending = None
        self.in_find = False
        self.find = self._new_find()
        self._find_rec = None
        self._last_score_compute = 0.0
        self._retry_click_ts = 0.0
        self._retry_tries = 0
        self._retry_scene = None
        log("F8：重置本轮，从「点任务导航 → 滚轮找帮派任务 → 见红按钮就点」重新开始")

    def bind(self) -> bool:
        if self.hwnd and gw.is_fresh_hwnd(self.hwnd, self.pid):
            return True
        t = gw.bind_target()
        if not t:
            return False
        self.target = t
        self.hwnd = t["hwnd"]
        self.pid = t["pid"]
        log(f"已绑定 MuMu 窗口: {t['title']} PID {t['pid']} "
            f"客户区 {t['client']['w']}x{t['client']['h']}")
        return True

    def size_ok(self) -> bool:
        w, h = gw.client_size(self.hwnd)
        ew, eh = EXPECTED_CLIENT_SIZE
        tw, th = CLIENT_SIZE_TOL
        if abs(w - ew) <= tw and abs(h - eh) <= th:
            return True
        now = time.time()
        if now - self._last_wait_log > 3.0:
            self._last_wait_log = now
            log(f"MuMu 客户区 {w}x{h} 偏离 {ew}x{eh}，暂不操作（恢复标准窗口自动继续）")
        return False

    def poll_input(self) -> None:
        now = time.time()
        f8 = bool(_user32.GetAsyncKeyState(VK_F8) & 0x8000)
        f9 = bool(_user32.GetAsyncKeyState(VK_F9) & 0x8000)
        end_key = bool(_user32.GetAsyncKeyState(VK_END) & 0x8000)

        if f8 and not self.f8_prev:
            self.reset_round()
        self.f8_prev = f8
        if f9 and not self.f9_prev:
            self.act_enabled = not self.act_enabled
            log(f"F9：自动操作 {'开启' if self.act_enabled else '暂停（只看不动）'}")
        self.f9_prev = f9
        if end_key and not self.end_prev:
            self.quit_flag = True
            log("END：收到退出指令")
        self.end_prev = end_key

    def start_mouse_watch(self) -> None:
        """独立高频线程抓用户左键点击，避免主循环 0.25s 轮询漏掉短点击。"""
        if getattr(self, "_mouse_watch_started", False):
            return
        self._mouse_watch_started = True
        threading.Thread(target=self._mouse_watch_loop, daemon=True).start()

    def _mouse_watch_loop(self) -> None:
        prev = False
        while not self.quit_flag:
            down = bool(_user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000)
            if down and not prev:
                now = time.time()
                if now >= self.ignore_input_until:
                    self.user_busy_until = now + 3.0
                    self._log_user_click(now)
            prev = down
            time.sleep(0.008)

    def _cursor_in_client(self):
        if not self.hwnd:
            return None
        pt = wt.POINT()
        if not _user32.GetCursorPos(ctypes.byref(pt)):
            return None
        if not _user32.ScreenToClient(self.hwnd, ctypes.byref(pt)):
            return None
        w, h = gw.client_size(self.hwnd)
        if not (0 <= pt.x < w and 0 <= pt.y < h):
            return None
        return int(pt.x), int(pt.y)

    def _log_user_click(self, now: float) -> None:
        """找东西弹窗期间记录用户左键点击（客户区坐标），供停手/接手后自学习。"""
        rec = self._find_rec
        if rec is None:
            return
        pos = self._cursor_in_client()
        if pos is None:
            return
        x, y = pos
        try:
            p = os.path.join(rec["dir"], "events.jsonl")
            with open(p, "a", encoding="utf-8") as f:
                f.write(json.dumps({"type": "mouse_down", "button": "left",
                                    "t": round(now, 3), "x": x, "y": y, "hit": True},
                                   ensure_ascii=False) + "\n")
        except Exception:
            pass

    def user_idle(self) -> bool:
        now = time.time()
        if now < self.user_busy_until:
            return False
        if bool(_user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000) and now >= self.ignore_input_until:
            return False
        return True

    def click(self, cx: int, cy: int, tag: str) -> bool:
        if not self.size_ok():
            return False
        self.ignore_input_until = time.time() + 0.25
        self.last_action_ts = time.time()
        ok = gw.click_client(self.hwnd, int(cx), int(cy))
        write_action({"act": "click", "xy": [int(cx), int(cy)], "tag": tag, "ok": bool(ok)})
        return ok

    def wheel(self, cx: int, cy: int, notches: int, tag: str) -> bool:
        if not self.size_ok():
            return False
        self.last_action_ts = time.time()
        ok = gw.wheel_client(self.hwnd, int(cx), int(cy), int(notches))
        write_action({"act": "wheel", "xy": [int(cx), int(cy)], "notches": int(notches),
                      "tag": tag, "ok": bool(ok)})
        return ok

    # ---------------- 画面识别 ----------------
    @staticmethod
    def panel_lines(bgr):
        return gang_ocr.ocr_strip(bgr, *TASK_PANEL_STRIP, max_side=736)

    @staticmethod
    def nav_lines(bgr):
        return gang_ocr.ocr_strip(bgr, *NAV_STRIP, max_side=736)

    @staticmethod
    def _is_task_word(s: str) -> bool:
        """OCR 对「任务」常识别成「任多/任努/仁务」，做容错。"""
        return s in ("任务", "任多", "任努", "仁务", "任务栏") or (
            len(s) <= 3 and s.startswith("任"))

    @staticmethod
    def is_task_panel(lines) -> bool:
        has_title = any(
            GangAssistant._is_task_word(s) and len(s) <= 4
            and 112 <= cy <= 158 and cx < 180
            for s, cx, cy, sc in lines
        )
        cards = [it for it in lines if 160 <= it[2] <= 610
                 and any(k in it[0] for k in PANEL_KEYWORDS) and it[3] >= 0.55]
        return bool(has_title and cards)

    @staticmethod
    def find_target(lines):
        best = None
        for s, cx, cy, sc in lines:
            if not (150 <= cy <= 610):
                continue
            if sc < 0.55:
                continue
            if cx > 330:
                continue
            if any(k in s for k in TARGET_KEYWORDS):
                if best is None or sc > best[3]:
                    best = (s, cx, cy, sc)
        return best

    @staticmethod
    def panel_sig(bgr) -> np.ndarray:
        crop = bgr[160:610, 8:378]
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (37, 45), interpolation=cv2.INTER_AREA).astype(np.float32)

    def still(self, prefix: str):
        bgr = gw.grab_bgr(self.hwnd) if self.hwnd else None
        if bgr is not None:
            p = os.path.join(ROOT, f"{prefix}_{datetime.now().strftime('%H%M%S')}.png")
            gw.save_png(p, bgr)
            return p, bgr
        return None, None

    def stop(self, reason: str) -> None:
        self.stage = "done"
        self.done_reason = reason
        p, bgr = self.still("_gang_stop")
        self._stop_sig = self.panel_sig(bgr) if bgr is not None else None
        self._stop_ts = time.time()
        self._resume_n = 0
        log(f"停手：{reason}" + (f"（现场图 {os.path.basename(p)}）" if p else ""))

    def _tick_done(self, now: float) -> None:
        """停手等你接手：你操作完、鼠标空闲且画面明显变化后，自动清状态继续跑。"""
        if not self.act_enabled:
            return
        if not self.bind() or not self.size_ok():
            return
        if not self.user_idle():
            self._resume_n = 0
            return
        bgr = gw.grab_bgr(self.hwnd)
        if bgr is None:
            return
        # 停手期间找东西面板还在：持续存帧（不写 count，留给学习时 OCR），保证用户点击前后的样本帧齐全
        if self.in_find and self._find_rec is not None and finditem.detect_panel(bgr)[0]:
            self._save_find_frame(bgr, extra={"case": "waiting_manual"})
        # 停手期间拼图弹窗还在：持续存帧，用户手动拼好后最后一帧即正确布局，用来学习新图样
        if self.in_puzzle and self._puz_rec is not None and puzzle.detect_puzzle(bgr)[0]:
            self._save_puzzle_frame(bgr, extra={"case": "manual_solving",
                                                "swaps_done": self.puz.get("swaps", 0)})
        sig = self.panel_sig(bgr)
        ref = self._stop_sig
        diff = float(np.mean(np.abs(sig - ref))) if (
            ref is not None and ref.shape == sig.shape) else 999.0
        if diff >= 8.0:
            self._resume_n += 1
            if self._resume_n >= 2 and now - self._stop_ts >= 1.0:
                self.stage = "auto"
                self.done_reason = ""
                if self.in_puzzle and self._puz_rec is not None:
                    self._learn_puzzle_manual(self._puz_rec)
                self.in_puzzle = False
                self.puz = self._new_puz()
                self._puz_rec = None
                self.in_guess = False
                self._guess_rec = None
                self._guess_start = 0.0
                self._guess_confirmed = False
                self._guess_pending = None
                rec = self._find_rec
                if rec is not None:
                    if not finditem.detect_panel(bgr)[0]:
                        self._save_find_frame(bgr, extra={"kind": "closed", "case": "manual_closed"}, force=True)
                    self._learn_find_session(rec)
                self.in_find = False
                self.find = self._new_find()
                self._find_rec = None
                self.task_card_clicks = 0
                self._stop_sig = None
                self._resume_n = 0
                self._last_wait_log = 0.0
                log(f"检测到你已接手处理完（画面变化 {diff:.1f}），自动继续")
        else:
            self._resume_n = 0
            if now - self._resume_log_ts >= 10.0:
                self._resume_log_ts = now
                log("停手中，等你接手处理…（你操作完、画面变了会自动继续）")

    # ---------------- 拼图（参照 D:\MHXY_RECORDER 的 handle_puzzle + SampleSession 存帧） ----------------
    @staticmethod
    def _new_puz() -> dict:
        return {
            "inst_start": 0.0, "swaps": 0, "prev_goal_key": None, "stable_n": 0,
            "manual": False, "layout_ordered": None, "layout_key": None,
            "layout_n": 0, "layout_registered": False, "last_clean_tiles": None,
        }

    def _puz_record_init(self, bgr) -> None:
        """本次拼图弹窗的存帧目录：recordings/puzzle_<时间>/frames + meta.json（参照 SampleSession）。"""
        base = os.path.join(ROOT, "recordings", "puzzle_" + time.strftime("%Y%m%d_%H%M%S"))
        name, k = base, 1
        while os.path.exists(name):
            name = f"{base}_{k}"
            k += 1
        os.makedirs(os.path.join(name, "frames"), exist_ok=True)
        self._puz_rec = {"dir": name, "index": 0, "frames": [], "last_t": -1e9, "last_small": None,
                         "last_write": 0.0}
        log(f"拼图存帧目录: {os.path.relpath(name, ROOT)}")

    def _save_puzzle_frame(self, bgr, extra: dict | None = None, force: bool = False) -> bool:
        """拼图帧去重落盘（拼图区 64x64 灰度差 <5.5 且 2s 内不重复存），并写 meta.json。"""
        rec = self._puz_rec
        if rec is None or bgr is None:
            return False
        now = time.time()
        roi = bgr[272:608, 58:324]
        small = cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (64, 64)).astype(np.float32)
        diff = float(np.abs(small - rec["last_small"]).mean()) if rec["last_small"] is not None else 999.0
        if not force and diff < 5.5 and (now - rec["last_t"]) < 2.0:
            return False
        rec["index"] += 1
        idx = rec["index"]
        rel = f"frames/{idx:06d}.png"
        gw.save_png(os.path.join(rec["dir"], rel), bgr)
        item = {"index": idx, "file": rel, "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "w": int(bgr.shape[1]), "h": int(bgr.shape[0]), "kind": "puzzle"}
        if extra:
            item.update({k: v for k, v in extra.items() if v is not None})
        rec["frames"].append(item)
        rec["last_t"] = now
        rec["last_small"] = small
        if now - rec["last_write"] >= 1.0 or force:
            rec["last_write"] = now
            try:
                meta = {"session": os.path.basename(rec["dir"]), "source": "gang_assistant",
                        "kind": "puzzle", "frame_count": len(rec["frames"]), "frames": rec["frames"]}
                with open(os.path.join(rec["dir"], "meta.json"), "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=1)
            except Exception as e:
                log(f"写拼图 meta.json 失败: {e!r}")
        return True

    def _register_puzzle_layout(self, p) -> None:
        """留白几何解出并实际拼成功的新图样 → 直接入库（下次走基准库，免样本）。"""
        ordered = p.get("layout_ordered")
        if ordered is None or p.get("layout_registered"):
            return
        p["layout_registered"] = True
        name = "auto_" + time.strftime("%m%d_%H%M%S")
        try:
            if puzzle.register_bank(name, ordered, {0: 0, 1: 1, 2: 2, 3: 3}):
                log(f"拼图留白几何解出 → 已自动入库 {name}")
        except Exception as e:
            log(f"拼图自动入库异常: {e!r}")

    def _learn_puzzle_manual(self, rec) -> None:
        """停手后用户手动拼完：用最后一张弹窗内帧的四块入待审队列，两次独立通关一致自动入库。"""
        if not rec:
            return
        fs = [f for f in rec.get("frames", []) if f.get("kind") == "puzzle"]
        if not fs:
            return
        try:
            for fm in reversed(fs):
                p = os.path.join(rec["dir"], fm["file"])
                if not os.path.exists(p):
                    continue
                im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
                if im is None:
                    continue
                tiles = puzzle.extract_tiles(im)
                if not tiles or any(t is None for t in tiles):
                    continue
                mb = puzzle.match_bank(tiles)
                if mb:
                    return
                res = gang_learner.record_puzzle_candidate(
                    tiles, source="manual_close:" + os.path.basename(rec["dir"]))
                st = res.get("status")
                if st == "promoted":
                    log(f"拼图手动通关学习：两次独立通关一致 → 已自动入库 {res.get('name')}")
                elif st == "queued":
                    log(f"拼图手动通关学习：库外新图样已入待审队列 {res.get('id')}"
                        f"（再手动拼出同图一次即自动入库）")
                else:
                    log(f"拼图手动通关学习：{res}")
                return
        except Exception as e:
            log(f"拼图手动通关学习出错: {e!r}")

    def _tick_puzzle(self, bgr, now: float) -> None:
        if not self.in_puzzle:
            self.in_puzzle = True
            self.puz = self._new_puz()
            self.puz["inst_start"] = now
            self.stage = "puzzle"
            self._puz_record_init(bgr)
            log("检测到拼图弹窗，开始识别（库命中/留白几何）并存帧学习")
        p = self.puz
        if p["manual"]:
            return

        tiles = puzzle.extract_tiles(bgr)
        bank_res = puzzle.match_bank(tiles) if tiles and all(t is not None for t in tiles) else None
        source = "bank" if bank_res else None
        if bank_res is None:
            bank_res = puzzle.solve_layout(bgr)   # 库未命中 → 留白几何
            if bank_res is not None and tiles and all(t is not None for t in tiles):
                source = "layout"
                key = tuple(sorted(bank_res["goal"].items()))
                if key == p["layout_key"]:
                    p["layout_n"] += 1
                else:
                    p["layout_key"] = key
                    p["layout_n"] = 1
                # 连续两拍同一布局才记下正确四块（防单帧误判入库）
                if p["layout_n"] >= 2 and p["layout_ordered"] is None:
                    p["layout_ordered"] = [tiles[bank_res["goal"][pos]].copy() for pos in range(4)]
        if tiles and all(t is not None for t in tiles):
            p["last_clean_tiles"] = [t.copy() for t in tiles]

        saved = self._save_puzzle_frame(bgr, extra={
            "bank_name": bank_res["name"] if bank_res else None,
            "resolved_by": source,
            "swaps_done": p["swaps"],
            "case": "manual" if p["manual"] else ("resolved" if bank_res else "unknown"),
        })

        if bank_res is None:
            # 出现 1.2s 内可能正在拖拽/动画半途，宽限后再判库外
            if now - p["inst_start"] >= 1.2:
                p["manual"] = True
                self.stop("库外新拼图：基准库和留白几何都没解出来，不盲点，已存帧学习，停手交给你")
            return

        goal = bank_res["goal"]
        gkey = tuple(sorted(goal.items()))
        if gkey == p["prev_goal_key"]:
            p["stable_n"] += 1
        else:
            p["prev_goal_key"] = gkey
            p["stable_n"] = 1
            return
        if p["stable_n"] < 2:
            return

        plan = puzzle.swap_plan({0: 0, 1: 1, 2: 2, 3: 3}, goal)
        if not plan:
            log(f"拼图 {bank_res['name']} 已处于归位状态，等弹窗自动关闭")
            return
        if p["swaps"] >= 4:
            p["manual"] = True
            self.stop("拼图交换达到 4 次保护上限仍未拼好，不明白，停手交给你")
            return

        fr, to = plan[0]
        c1 = puzzle.CELL_CENTERS[fr]
        c2 = puzzle.CELL_CENTERS[to]
        inv_before = {v: k for k, v in goal.items()}
        inv_arr = [inv_before[i] for i in range(4)]
        inv_arr[fr], inv_arr[to] = inv_arr[to], inv_arr[fr]   # 交换后 inv[pos]=标准块编号

        p["swaps"] += 1
        log(f"拼图 {bank_res['name']}（{source}）第{p['swaps']}次交换: 格{fr}->格{to} @({c1[0]},{c1[1]})->({c2[0]},{c2[1]})")
        ok1 = self.click(c1[0], c1[1], f"puzzle:{bank_res['name']}:pick{fr}")
        time.sleep(0.14)
        ok2 = self.click(c2[0], c2[1], f"puzzle:{bank_res['name']}:place{to}")
        if not (ok1 and ok2):
            p["manual"] = True
            self.stop("拼图交换点击没点成（窗口被遮挡或尺寸不符），停手交给你")
            return

        # 闭环验证：等 0.5s 抓帧核对
        time.sleep(0.50)
        img2 = gw.grab_bgr(self.hwnd)
        if img2 is None:
            return
        self._save_puzzle_frame(img2, extra={"bank_name": bank_res["name"], "after_swap": p["swaps"]}, force=True)
        if not puzzle.detect_puzzle(img2)[0]:
            log(f"拼图 {bank_res['name']} 自动拼好并关闭！")
            self._register_puzzle_layout(p)
            self.puz = self._new_puz()
            self.in_puzzle = False
            self.stage = "auto"
            self.last_action_ts = time.time()
            return

        def _inv_of(img):
            tt = puzzle.extract_tiles(img)
            br = (puzzle.match_bank(tt) if tt and all(t is not None for t in tt) else None) or puzzle.solve_layout(img)
            if not br:
                return None
            m = {v: k for k, v in br["goal"].items()}
            return [m[i] for i in range(4)]

        ok = _inv_of(img2) == inv_arr
        if not ok:
            time.sleep(0.35)
            img3 = gw.grab_bgr(self.hwnd)
            if img3 is not None and puzzle.detect_puzzle(img3)[0]:
                ok = _inv_of(img3) == inv_arr
        if ok:
            p["prev_goal_key"] = None
            p["stable_n"] = 0
            log(f"拼图交换核对通过（{p['swaps']}/最多4），继续下一对")
        else:
            p["manual"] = True
            self.stop("拼图交换后画面与预期不符，停手不再点这张拼图，现场图已存交给你")

    # ---------------- 找东西（参照 D:\MHXY_RECORDER 的 handle_find / finditem.py） ----------------
    FIND_SCROLL_POS = (193, 546)      # 屏幕 3/4 高度(546/728)处、第5行物品格中间，滚轮下翻落点
    FIND_SCROLL_ALT = (192, 520)      # 备用落点（同在第5行格内偏上）：一次没滚动用它再试
    FIND_SCROLL_NOTCHES = -3          # 每次向下滚 3 格（约半屏行，前后有重叠不漏物品）
    FIND_MAX_SCROLLS = 16
    DEFAULT_FIND_THRESHOLD = 0.72     # 与师门 coop_config.json 的 default_coop_threshold 一致
    FIND_CAT_THRESHOLDS = {"复活药": 0.80, "精魄灵石": 0.92}

    @staticmethod
    def _new_find() -> dict:
        return {
            "cat": "", "raw_cat": "", "item_names": None, "need": None, "cnt": None, "count_txt": "",
            "last_ocr_t": 0.0, "last_ocr_count_sig": None, "last_ocr_banner_sig": None,
            "grid_sig": None, "grid_stable_since": 0.0,
            "score_list": None, "score_t": 0.0, "score_grid_sig": None, "score_cnt": None,
            "tried_feats": [], "scroll_sig": None, "scroll_stuck": 0, "scroll_count": 0,
            "scroll_fail": 0, "scroll_exhausted": False, "last_scroll_t": 0.0,
            "last_log_t": 0.0,
        }

    def _find_threshold(self, cat: str) -> float:
        base = finditem.category_threshold(cat)
        over = self.FIND_CAT_THRESHOLDS.get(cat, self.DEFAULT_FIND_THRESHOLD)
        return max(float(base), float(over))

    @staticmethod
    def _resolve_find_target(name: str):
        """OCR 目标名 → (图标库类别, 指定物品名列表或 None)。

        师门找东西题目常是大类（暗器/头饰…），帮派任务会给具体物品（地狱灵芝/…），
        具体物品在 items.json 里归属某个类别：这里把物品名也解析到它所属类别并按单物品打分。
        """
        if not name:
            return "", None
        bank = finditem.load_bank()
        cat = finditem.resolve_category(name)
        if cat in bank["cat_idx"]:
            return cat, None
        t = name.replace(" ", "")
        exact = [n for n in bank["names"] if n.replace(" ", "") == t]
        cand = exact
        if not cand:
            cand = [n for n in bank["names"]
                    if len(n) >= 2 and (t in n.replace(" ", "") or n.replace(" ", "") in t)]
            if len(cand) != 1:
                return cat, None
        for c, lst in bank["categories"].items():
            if any(n in lst for n in cand):
                return c, cand
        return cat, None

    @staticmethod
    def _score_cells_named(img, item_names, skip_marked: bool = True) -> list:
        """只按指定物品模板给可见格打分（与 finditem.score_cells 同口径，供具体物品题用）。"""
        bank = finditem.load_bank()
        idx = [i for i, n in enumerate(bank["names"])
               if n in item_names or any(n.startswith(it + "(") or n.startswith(it + "（")
                                         for it in item_names)]
        if not idx or bank["feats"] is None:
            return []
        out = []
        for c in finditem.grid_cells(img):
            if skip_marked and finditem.already_marked(c["tile"]):
                continue
            f = finditem.tile_feat(c["tile"])
            sc = finditem._cell_scores(f, bank)
            best_i = max(idx, key=lambda k: float(sc[k]))
            out.append({"index": c["index"], "row": c["row"], "col": c["col"],
                        "center": c["center"], "box": c["box"],
                        "score": float(sc[best_i]), "name": bank["names"][best_i]})
        out.sort(key=lambda r: -r["score"])
        return out

    @staticmethod
    def _grid_signature(bgr) -> np.ndarray:
        roi = bgr[250:645, 8:380]
        return cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (48, 80)).astype(np.float32)

    @staticmethod
    def _scene_sig(bgr) -> np.ndarray:
        return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (24, 45)).astype(np.float32)

    def _find_record_init(self) -> None:
        """本次找东西弹窗的存帧目录：recordings/find_<时间>/frames + meta.json（供以后学习）。"""
        base = os.path.join(ROOT, "recordings", "find_" + time.strftime("%Y%m%d_%H%M%S"))
        name, k = base, 1
        while os.path.exists(name):
            name = f"{base}_{k}"
            k += 1
        os.makedirs(os.path.join(name, "frames"), exist_ok=True)
        self._find_rec = {"dir": name, "index": 0, "frames": [], "last_t": -1e9,
                          "last_small": None, "last_write": 0.0}
        log(f"找东西存帧目录: {os.path.relpath(name, ROOT)}")

    def _learn_find_session(self, rec) -> None:
        """会话结束/用户接手完成后，把用户手动点击的正样本学进 find_bank 副表。"""
        if not rec:
            return
        try:
            gang_learner.learn_session(rec["dir"])
        except Exception as e:
            log(f"找东西自学习出错: {e!r}")

    def _save_find_frame(self, bgr, extra: dict | None = None, force: bool = False) -> bool:
        """找东西整帧去重落盘（网格区 64x64 灰度差 <2.8 且 2.2s 内不重复），并写 meta.json。"""
        rec = self._find_rec
        if rec is None or bgr is None:
            return False
        now = time.time()
        roi = bgr[250:645, 8:380]
        small = cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (64, 64)).astype(np.float32)
        diff = float(np.abs(small - rec["last_small"]).mean()) if rec["last_small"] is not None else 999.0
        if not force and diff < 2.8 and (now - rec["last_t"]) < 2.2:
            return False
        rec["index"] += 1
        idx = rec["index"]
        rel = f"frames/{idx:06d}.png"
        gw.save_png(os.path.join(rec["dir"], rel), bgr)
        item = {"index": idx, "file": rel, "t": round(now, 3),
                "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "w": int(bgr.shape[1]), "h": int(bgr.shape[0]), "kind": "find"}
        if extra:
            item.update({k: v for k, v in extra.items() if v is not None})
        rec["frames"].append(item)
        rec["last_t"] = now
        rec["last_small"] = small
        if now - rec["last_write"] >= 1.0 or force:
            rec["last_write"] = now
            try:
                meta = {"session": os.path.basename(rec["dir"]), "source": "gang_assistant",
                        "kind": "find", "frame_count": len(rec["frames"]), "frames": rec["frames"]}
                with open(os.path.join(rec["dir"], "meta.json"), "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=1)
            except Exception as e:
                log(f"写找东西 meta.json 失败: {e!r}")
        return True

    def _find_target_fresh(self, bgr, force_ocr: bool = False) -> None:
        f = self.find
        now = time.time()
        bx1, by1, bx2, by2 = 24, 191, 245, 217
        banner_sig = cv2.resize(cv2.cvtColor(bgr[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY), (40, 6)).astype(np.float32)
        csig = finditem.count_strip(bgr)
        cnt_sig_small = cv2.resize(cv2.cvtColor(csig, cv2.COLOR_BGR2GRAY), (36, 23)).astype(np.float32)

        need_ocr = force_ocr or f["cat"] == ""
        if not need_ocr and f["last_ocr_count_sig"] is not None:
            if float(np.abs(cnt_sig_small - f["last_ocr_count_sig"]).mean()) > 5.0:
                need_ocr = True
            elif float(np.abs(banner_sig - f["last_ocr_banner_sig"]).mean()) > 6.0:
                need_ocr = True
        if not need_ocr and now - f["last_ocr_t"] > 5.0 and self.user_idle():
            need_ocr = True
        if need_ocr and (force_ocr or now - f["last_ocr_t"] >= 0.4):
            info = finditem.read_target_fast(bgr)
            raw_cat = info.get("category", "")
            cat, item_names = self._resolve_find_target(raw_cat)
            c, n = finditem.parse_count(info.get("count", ""))
            f["cat"] = cat
            f["item_names"] = item_names
            f["raw_cat"] = raw_cat
            f["cnt"] = c
            f["need"] = n if n is not None else (info.get("need") if info.get("need") is not None else f["need"])
            if c is not None and f["need"] is not None:
                f["count_txt"] = f"{c}/{f['need']}"
            f["last_ocr_t"] = now
            f["last_ocr_count_sig"] = cnt_sig_small
            f["last_ocr_banner_sig"] = banner_sig

    def _tick_find(self, bgr, now: float) -> None:
        if not self.in_find:
            self.in_find = True
            self.find = self._new_find()
            self.stage = "find"
            self._find_record_init()
            log("检测到找东西面板，开始识别目标并存帧")
        f = self.find

        # 网格稳定跟踪（防滚轮滚动途中点飞格）
        gsig = self._grid_signature(bgr)
        if f["grid_sig"] is None or float(np.abs(gsig - f["grid_sig"]).mean()) > 1.8:
            f["grid_stable_since"] = now
            f["grid_sig"] = gsig

        self._find_target_fresh(bgr)
        cat, cnt, need = f["cat"], f["cnt"], f["need"]

        def _log_wait(msg: str):
            if now - f["last_log_t"] >= 1.5:
                f["last_log_t"] = now
                log(msg)

        # 1) 存帧（去重 + category/count 预标注，供以后学习）
        self._save_find_frame(bgr, extra={"category": cat or None,
                                          "target": (f["item_names"][0] if f.get("item_names") else None),
                                          "count": f["count_txt"] or None,
                                          "case": "finding" if cat else "unknown"})

        # 2) 自动点击门槛
        if not self.act_enabled:
            _log_wait(f"找东西({cat or '识别中'} {f['count_txt']})：自动点击已暂停")
            return
        if now - f["grid_stable_since"] < 0.45:
            _log_wait(f"找东西({cat or '…'})：网格画面刚变化，等滚动稳定…")
            return
        if not cat or cat not in finditem.load_bank()["cat_idx"] or need is None or cnt is None:
            _log_wait(f"找东西目标未确认/类别不在图标库({cat or '?'}/{f['count_txt'] or '?'})，不盲点，存帧中，等你手动")
            if now - f["last_ocr_t"] >= 0.9:
                self._find_target_fresh(bgr, force_ocr=True)
            return
        if cnt >= need:
            _log_wait(f"找东西({cat})计数已满 {cnt}/{need}，等弹窗自动关闭")
            return

        # 得分缓存：网格签名、计数、目标类别未变且距上次计算 <1.5s 直接复用
        grid_key = hashlib.md5(gsig.tobytes()).hexdigest()
        if (f["score_list"] is None or f["score_grid_sig"] != grid_key
                or f["score_cnt"] != cnt or now - f["score_t"] > 1.5
                or f.get("score_item_names") != f["item_names"]):
            if now - self._last_score_compute >= 0.5:
                if f["item_names"]:
                    f["score_list"] = self._score_cells_named(bgr, f["item_names"], skip_marked=True)
                else:
                    f["score_list"] = finditem.score_cells(bgr, cat, skip_marked=True)
                f["score_t"] = now
                f["score_grid_sig"] = grid_key
                f["score_cnt"] = cnt
                f["score_item_names"] = f["item_names"]
                self._last_score_compute = now
        scored = f["score_list"] or []
        if not scored:
            _log_wait(f"找东西({cat})暂无可评分格")
            return

        thr = self._find_threshold(cat)
        top_score = scored[0]["score"]
        cand = None
        cells = None
        for item in scored:
            if item["score"] < thr:
                break
            cx, cy = item["center"]
            if cells is None:
                cells = {c["center"]: c["tile"] for c in finditem.grid_cells(bgr)}
            tile = cells.get((cx, cy))
            if tile is None:
                continue
            feat = finditem.tile_feat(tile)
            if any(self._feat_sim(feat, tf) > 0.92 for tf in f["tried_feats"]):
                continue
            cand = (item, tile, feat)
            break

        if cand is None:
            # 当前可见区没有 ≥阈值/没试过的格：滚轮下翻（参照师门：主落点+备用落点）
            if not f["scroll_exhausted"] and now - f["last_scroll_t"] >= 0.9:
                moved = (f["scroll_sig"] is None
                         or float(np.abs(gsig - f["scroll_sig"]).mean()) >= 1.8)
                if f["scroll_sig"] is not None and not moved:
                    f["scroll_stuck"] += 1
                else:
                    f["scroll_stuck"] = 0
                spots = (self.FIND_SCROLL_POS, self.FIND_SCROLL_ALT)
                if f["scroll_stuck"] >= 2 * len(spots) or f["scroll_count"] >= self.FIND_MAX_SCROLLS:
                    f["scroll_exhausted"] = True
                else:
                    sx, sy = spots[min(f["scroll_stuck"], len(spots) - 1) % len(spots)]
                    ok = self.wheel(sx, sy, self.FIND_SCROLL_NOTCHES, f"find:scroll:{cat}")
                    f["last_scroll_t"] = time.time()
                    if ok:
                        f["scroll_sig"] = gsig
                        f["scroll_count"] += 1
                        f["scroll_fail"] = 0
                        f["score_list"] = None
                        self._last_score_compute = 0.0
                        spot_txt = "" if f["scroll_stuck"] == 0 else f"（换落点({sx},{sy})重试）"
                        log(f"找东西({cat})当前可见最高 {top_score:.2f} < 阈值 {thr:.2f}，"
                            f"滚轮下翻找下面物品 @({sx},{sy})（第{f['scroll_count']}次）{spot_txt}")
                        return
                    f["scroll_fail"] += 1
                    if f["scroll_fail"] >= 3:
                        f["scroll_exhausted"] = True
            tip = "已翻到底" if f["scroll_exhausted"] else "刚下翻，等画面稳定再评"
            _log_wait(f"找东西({cat})可见最高 {top_score:.2f} < 阈值 {thr:.2f}（或已试过），{tip}，安静等你手动")
            return

        item, tile, feat = cand
        cx, cy = item["center"]
        c0 = cnt
        log(f"找东西({cat})高置信点击格#{item['index']} 分{item['score']:.3f} 匹配[{item['name']}] @({cx},{cy})")
        if not self.click(cx, cy, f"find:{cat}:{item['score']:.2f}"):
            self._find_click_fail += 1
            if self._find_click_fail >= 2:
                self.stop("找东西点击失败（MuMu 窗口可能被遮挡/不在前台），停手等窗口露出后自动继续")
            return
        self._find_click_fail = 0

        # 0.58s 内分段等待，用户抢鼠标立刻让位不算点错
        t_end = time.time() + 0.58
        user_interrupted = False
        while time.time() < t_end:
            self.poll_input()
            if self.quit_flag:
                return
            if time.time() >= self.ignore_input_until:
                if bool(_user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000):
                    user_interrupted = True
                    break
            time.sleep(0.04)
        if user_interrupted:
            self.user_busy_until = time.time() + 2.0
            log("找东西自点后检测到用户接管鼠标，让位不判 miss")
            return

        im2 = gw.grab_bgr(self.hwnd)
        if im2 is None:
            self.user_busy_until = time.time() + 1.5
            return
        if not finditem.detect_panel(im2)[0]:
            log(f"找东西({cat})点击后弹窗关闭（目标完成），本局自动结束")
            self._save_find_frame(im2, extra={"category": cat, "count": f["count_txt"], "case": "solved",
                                              "kind": "closed"}, force=True)
            self._learn_find_session(self._find_rec)
            self.in_find = False
            self.find = self._new_find()
            self._find_rec = None
            self.stage = "auto"
            self.last_action_ts = time.time()
            return

        info2 = finditem.read_target_fast(im2)
        c2, n2 = finditem.parse_count(info2.get("count", ""))
        f["last_ocr_count_sig"] = cv2.resize(
            cv2.cvtColor(finditem.count_strip(im2), cv2.COLOR_BGR2GRAY), (36, 23)).astype(np.float32)
        f["last_ocr_t"] = time.time()
        if c2 is not None:
            f["cnt"] = c2
            if n2 is not None:
                f["need"] = n2
            f["count_txt"] = f"{c2}/{f['need']}" if f["need"] is not None else f["count_txt"]

        # 同位置格出现绿勾标记也视为命中确认
        marked_ok = False
        if c2 is None:
            for ccell in finditem.grid_cells(im2):
                ccx, ccy = ccell["center"]
                if ((ccx - cx) ** 2 + (ccy - cy) ** 2) ** 0.5 < 12.0 and finditem.already_marked(ccell["tile"]):
                    marked_ok = True
                    break

        if (c2 is not None and c2 > c0) or marked_ok:
            log(f"找东西({cat})命中确认！计数 {c0}->{c2}，继续找下一个高置信格")
            self._save_find_frame(im2, extra={"category": cat, "count": f["count_txt"], "case": "hit"}, force=True)
            f["grid_stable_since"] = time.time() - 0.2
            time.sleep(0.20)
        else:
            f["tried_feats"].append(feat)
            if len(f["tried_feats"]) > 30:
                f["tried_feats"] = f["tried_feats"][-30:]
            self.user_busy_until = time.time() + 3.5
            log(f"找东西({cat})点格#{item['index']}(分{item['score']:.2f})后未涨计数，已记入排除并让你接管3.5s")

    @staticmethod
    def _feat_sim(a: np.ndarray, b: np.ndarray) -> float:
        if a is None or b is None or len(a) != len(b):
            return 0.0
        la, lb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if la < 1e-6 or lb < 1e-6:
            return 0.0
        return float(np.dot(a, b) / (la * lb))

    # ---------------- 找东西失败弹窗：只点右侧红「再来一次」，左侧蓝「我休息一下」绝不点 ----------------
    @staticmethod
    def _find_retry_button(bgr):
        """参照 shimen_coop.find_retry_button：底部右红「再来一次」+左蓝含「休息」+中部失败文案+顶部任务条。"""
        if bgr is None or bgr.shape[:2] != (728, 387):
            return None
        bl = gang_ocr.ocr_strip(bgr, 595, 660, max_side=640)
        cand = None
        for s, cx, cy, sc in bl:
            if "再来一次" in s and cx >= 130 and 595 <= cy <= 660 and sc >= 0.80:
                cand = (cx, cy, sc)
                break
        if cand is None:
            return None
        if not any("休息" in s and cx < 130 for s, cx, cy, sc in bl):
            return None
        tl = gang_ocr.ocr_strip(bgr, 118, 216, max_side=640)
        top_txt = "".join(s for s, *_ in tl)
        if not any(w in top_txt for w in ("帮派", "师门", "任务")):
            return None
        mid = gang_ocr.ocr_strip(bgr, 420, 600, max_side=640)
        mid_txt = "".join(s for s, *_ in mid)
        if not any(w in mid_txt for w in ("整理", "找找", "库存", "少侠")):
            return None
        return cand

    def _try_find_retry(self, bgr, now: float) -> bool:
        retry = self._find_retry_button(bgr)
        if retry is None:
            if now - self._retry_click_ts > 2.0:
                self._retry_tries = 0
                self._retry_scene = None
            return False
        cx, cy, sc = retry
        if now - self._retry_click_ts < 1.0:
            return True
        sig = self._scene_sig(bgr)
        if self._retry_scene is not None and float(np.abs(sig - self._retry_scene).mean()) < 6.0:
            self._retry_tries += 1
        else:
            self._retry_tries = 1
        if self._retry_tries >= 4:
            self.stop("找东西失败弹窗「再来一次」连点 4 次画面没推进，停手交给你")
            return True
        ok = self.click(cx, cy, "find:retry_再来一次")
        self._retry_click_ts = now
        if ok:
            self._retry_scene = sig
            self.in_find = False
            self.find = self._new_find()
            self._find_rec = None
        log(f"找东西失败弹窗：点红色「再来一次」@({cx},{cy})（匹配 {sc:.2f}），重开找东西"
            + ("" if ok else "（点击被遮挡/失败，下一拍重试）"))
        return True

    # ---------------- 猜图：中间轮廓图 vs 下方 4 个小人；先查模板库（每答对一个自动入库），库外用形状比对兜底 ----------------
    # 面板坐标（387x728 客户区实测）：中间轮廓区 + 底部 4 个选项格 (x, y, w, h)
    GUESS_CENTER_ROI = (26, 240, 360, 535)      # x1, y1, x2, y2
    GUESS_TILES = [(22, 569, 75, 71), (111, 569, 75, 71),
                   (201, 569, 75, 71), (290, 569, 75, 71)]
    GUESS_MIN_IOU = 0.65        # 形状兜底：最高 IoU 下限
    GUESS_MIN_MARGIN = 0.08     # 形状兜底：最高分需领先第二名的余量（拿不准就停手）
    GUESS_BANK_DIR = os.path.join(ROOT, "guess_bank")   # 学过的猜图模板：每个角色一套 center.png + option.png
    GUESS_BANK_CENTER_IOU = 0.86   # 中心轮廓匹配模板的下限
    GUESS_BANK_OPTION_IOU = 0.70   # 选项剪影匹配模板选项的下限
    GUESS_BANK_OPTION_MARGIN = 0.06

    def _guess_record_init(self) -> None:
        base = os.path.join(ROOT, "recordings", "guess_" + time.strftime("%Y%m%d_%H%M%S"))
        name, k = base, 1
        while os.path.exists(name):
            name = f"{base}_{k}"
            k += 1
        os.makedirs(os.path.join(name, "frames"), exist_ok=True)
        self._guess_rec = {"dir": name, "index": 0, "frames": [], "last_t": -1e9,
                           "last_small": None, "last_write": 0.0}
        log(f"猜图存帧目录: {os.path.relpath(name, ROOT)}")

    def _save_guess_frame(self, bgr, extra: dict | None = None, force: bool = False) -> bool:
        rec = self._guess_rec
        if rec is None or bgr is None:
            return False
        now = time.time()
        small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (64, 64)).astype(np.float32)
        diff = float(np.abs(small - rec["last_small"]).mean()) if rec["last_small"] is not None else 999.0
        if not force and diff < 3.0 and (now - rec["last_t"]) < 2.0:
            return False
        rec["index"] += 1
        idx = rec["index"]
        rel = f"frames/{idx:06d}.png"
        gw.save_png(os.path.join(rec["dir"], rel), bgr)
        item = {"index": idx, "file": rel, "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "kind": "guess"}
        if extra:
            item.update({k: v for k, v in extra.items() if v is not None})
        rec["frames"].append(item)
        rec["last_t"] = now
        rec["last_small"] = small
        if now - rec["last_write"] >= 1.0 or force:
            rec["last_write"] = now
            try:
                meta = {"session": os.path.basename(rec["dir"]), "source": "gang_assistant",
                        "kind": "guess", "frame_count": len(rec["frames"]), "frames": rec["frames"]}
                with open(os.path.join(rec["dir"], "meta.json"), "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=1)
            except Exception as e:
                log(f"写猜图 meta.json 失败: {e!r}")
        return True

    @staticmethod
    def _guess_title_text(bgr) -> str:
        lines = gang_ocr.ocr_strip(bgr, 100, 160, max_side=640)
        return "".join(s for s, *_ in lines)

    @staticmethod
    def _guess_norm_mask(m: np.ndarray, size: int = 128, pad: int = 10):
        """把剪影外接框拉伸到固定 108x108 居中画布（只比形状；拉伸归一化消除抠图宽高 2~3px 抖动）。"""
        ys, xs = np.where(m > 0)
        if len(xs) == 0:
            return None
        crop = (m[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0).astype(np.uint8) * 255
        side = size - 2 * pad
        r = cv2.resize(crop, (side, side), interpolation=cv2.INTER_NEAREST)
        out = np.zeros((size, size), np.uint8)
        out[pad:pad + side, pad:pad + side] = r
        return out

    @staticmethod
    def _guess_center_mask(bgr) -> np.ndarray:
        """中心轮廓剪影：面板区亮度 Otsu 自适应阈值（轮廓比云背景暗），去小噪点。"""
        x1, y1, x2, y2 = GangAssistant.GUESS_CENTER_ROI
        v = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)[:, :, 2]
        t, m = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        if not (160 <= t <= 220):
            _, m = cv2.threshold(v, 195, 255, cv2.THRESH_BINARY_INV)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        keep = np.zeros_like(m)
        for i in range(1, n):
            if stats[i, 4] >= 20:
                keep[lab == i] = 255
        full = np.zeros(bgr.shape[:2], np.uint8)
        full[y1:y2, x1:x2] = keep
        return full

    @staticmethod
    def _guess_option_mask(bgr, tile):
        """选项格里的小人剪影：按格子浅蓝底抠前景（非背景像素），去小噪点。"""
        x, y, w, h = tile
        x1, y1, x2, y2 = x + 4, y + 4, x + w - 4, y + h - 4
        inner = bgr[y1:y2, x1:x2]
        a = inner.astype(np.int16)
        b, g, r = a[:, :, 0], a[:, :, 1], a[:, :, 2]
        bg = (b > 220) & (g > 190) & (r > 175) & (b - r > 15)
        m = (~bg).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        keep = np.zeros_like(m)
        for i in range(1, n):
            if stats[i, 4] >= 6:
                keep[lab == i] = 255
        full = np.zeros(bgr.shape[:2], np.uint8)
        full[y1:y2, x1:x2] = keep
        return full

    @staticmethod
    def _mask_iou(a: np.ndarray, b: np.ndarray, max_shift: int = 8):
        """两幅二值剪影对齐后的最大 IoU（允许 ±max_shift 像素平移，抵消抠图/轮廓偏移）。

        用 matchTemplate 一次算出所有平移的 overlap（等价于原来的 17×17 次 warpAffine，
        因为裁剪图四周有留白，平移范围内图像面积不变，union = sumA + sumB - overlap）。
        """
        A = (a > 0).astype(np.uint8)
        B = (b > 0).astype(np.uint8)
        if A.shape != B.shape or A.size == 0:
            return 0.0, (0, 0)
        sa, sb = int(A.sum()), int(B.sum())
        if sa == 0 or sb == 0:
            return 0.0, (0, 0)
        P = cv2.copyMakeBorder(A, max_shift, max_shift, max_shift, max_shift,
                               cv2.BORDER_CONSTANT, value=0)
        res = cv2.matchTemplate(P, B, cv2.TM_CCORR)
        _, mv, _, ml = cv2.minMaxLoc(res)
        inter = int(round(float(mv)))
        union = sa + sb - inter
        if union <= 0:
            return 0.0, (0, 0)
        return float(inter / float(union)), (int(ml[0]) - max_shift, int(ml[1]) - max_shift)

    @classmethod
    def _guess_panel_present(cls, bgr, allow_marked: bool = False) -> bool:
        """不依赖标题横幅的结构判定：中间一块大轮廓剪影 + 下方 4 个浅蓝底方框选项（各有小人）。

        「猜图」横幅有时会被成就通知条（如“兵不血刃…”）顶掉，所以不用模板/标题判面板，
        只看结构：中心剪影面积/外接框 + 4 个选项格边框底色占比 + 格内前景像素数。
        """
        if bgr is None or bgr.shape[:2] != (728, 387):
            return False
        cm = cls._guess_center_mask(bgr)
        ys, xs = np.where(cm > 0)
        if len(xs) < 4000 or len(xs) > 28000:
            return False
        bw, bh = int(xs.max() - xs.min()), int(ys.max() - ys.min())
        if bw < 80 or bh < 70 or bw > 310 or bh > 310:
            return False
        for tile in cls.GUESS_TILES:
            x, y, w, h = tile
            inner = bgr[y + 4:y + h - 4, x + 4:x + w - 4]
            if allow_marked and finditem.already_marked(inner):
                continue
            top = bgr[y + 1:y + 3, x + 2:x + w - 2].reshape(-1, 3).astype(np.int16)
            bot = bgr[y + h - 3:y + h - 1, x + 2:x + w - 2].reshape(-1, 3).astype(np.int16)
            rg = np.vstack([top, bot])
            b, g, r = rg[:, 0], rg[:, 1], rg[:, 2]
            bgfrac = float(((b > 235) & (g > 195) & (g < 235) & (r > 180) & (r < 225) & (b - r > 15)).mean())
            if bgfrac < 0.80:
                return False
            om = cls._guess_option_mask(bgr, tile)
            fa = int((om > 0).sum())
            if fa < 200 or fa > 4000:
                return False
        return True

    def _guess_prepare(self, bgr):
        """提取归一化的中心剪影 + 4 个选项剪影；缺任何一个返回 None。"""
        cm = self._guess_center_mask(bgr)
        ys, xs = np.where(cm > 0)
        if len(xs) < 1500 or (xs.max() - xs.min()) < 60 or (ys.max() - ys.min()) < 60:
            return None
        A = self._guess_norm_mask(cm)
        if A is None:
            return None
        opts = []
        for i, tile in enumerate(self.GUESS_TILES):
            om = self._guess_option_mask(bgr, tile)
            if int((om > 0).sum()) < 150:
                return None
            ys2, xs2 = np.where(om > 0)
            if (xs2.max() - xs2.min()) < 12 or (ys2.max() - ys2.min()) < 20:
                return None
            B = self._guess_norm_mask(om)
            if B is None:
                return None
            opts.append({"index": i, "mask": B,
                         "center": (tile[0] + tile[2] // 2, tile[1] + tile[3] // 2)})
        return A, opts

    def _guess_scores(self, bgr):
        """形状比对兜底：返回按 IoU 降序的候选列表；提不出来返回 None。"""
        prep = self._guess_prepare(bgr)
        if not prep:
            return None
        A, opts = prep
        out = []
        for o in opts:
            iou, shift = self._mask_iou(A, o["mask"])
            out.append({"index": o["index"], "iou": iou, "shift": shift,
                        "center": o["center"], "mask": o["mask"]})
        out.sort(key=lambda d: -d["iou"])
        return out

    @classmethod
    def _guess_load_bank(cls):
        """读 guess_bank/ 模板库：每个角色一套 center.png（轮廓）+ option.png（正确选项剪影）。"""
        bank = []
        d0 = cls.GUESS_BANK_DIR
        if not os.path.isdir(d0):
            return bank
        for name in sorted(os.listdir(d0)):
            d = os.path.join(d0, name)
            pc, po = os.path.join(d, "center.png"), os.path.join(d, "option.png")
            if not (os.path.isfile(pc) and os.path.isfile(po)):
                continue
            try:
                c = cv2.imdecode(np.fromfile(pc, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                o = cv2.imdecode(np.fromfile(po, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            except Exception:
                continue
            if c is None or o is None:
                continue
            bank.append({"name": name, "center": c, "option": o})
        return bank

    def _guess_register(self, A, B):
        """猜图答对（绿勾确认）后，把该角色的中心轮廓 + 正确选项剪影存入模板库，以后同类直接命中。"""
        if A is None or B is None:
            return None
        for e in self._guess_bank:
            if e["center"].shape == A.shape:
                ci, _ = self._mask_iou(A, e["center"])
                if ci >= 0.95:
                    return None
        base = "auto_" + time.strftime("%m%d_%H%M%S")
        d = os.path.join(self.GUESS_BANK_DIR, base)
        k = 1
        while os.path.exists(d):
            d = os.path.join(self.GUESS_BANK_DIR, f"{base}_{k}")
            k += 1
        os.makedirs(d, exist_ok=True)
        cv2.imencode(".png", A)[1].tofile(os.path.join(d, "center.png"))
        cv2.imencode(".png", B)[1].tofile(os.path.join(d, "option.png"))
        name = os.path.basename(d)
        try:
            with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
                json.dump({"name": name, "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                           "verified_by": "green_tick"}, f, ensure_ascii=False, indent=1)
        except Exception as e:
            log(f"写猜图模板 meta 失败: {e!r}")
        self._guess_bank.append({"name": name, "center": A, "option": B})
        return name

    def _guess_bank_match(self, A, opts):
        """先查模板库：当前中心轮廓命中某个学过角色 → 再按该角色的正确选项剪影挑选项（选项会换位）。"""
        if not self._guess_bank:
            return None
        best = None
        for e in self._guess_bank:
            if e["center"].shape != A.shape:
                continue
            ci, _ = self._mask_iou(A, e["center"])
            if best is None or ci > best[0]:
                best = (ci, e)
        if best is None or best[0] < self.GUESS_BANK_CENTER_IOU:
            return None
        ci, e = best
        sc = []
        for o in opts:
            if e["option"].shape != o["mask"].shape:
                continue
            oi, _ = self._mask_iou(e["option"], o["mask"])
            sc.append({"index": o["index"], "iou": float(oi), "center": o["center"], "mask": o["mask"]})
        if len(sc) < 4:
            return None
        sc.sort(key=lambda x: -x["iou"])
        if sc[0]["iou"] < self.GUESS_BANK_OPTION_IOU or sc[0]["iou"] - sc[1]["iou"] < self.GUESS_BANK_OPTION_MARGIN:
            return None
        return {"name": e["name"], "center_iou": float(ci), "scores": sc}

    @staticmethod
    def _guess_tile_marked(bgr, idx: int) -> bool:
        """该选项格是否已盖上灰底+亮绿勾（猜图答对标记，与找东西绿勾同一判定）。"""
        x, y, w, h = GangAssistant.GUESS_TILES[idx]
        tile = bgr[y + 4:y + h - 4, x + 4:x + w - 4]
        return bool(finditem.already_marked(tile))

    def _tick_guess(self, bgr, now: float) -> None:
        if not self.in_guess:
            self.in_guess = True
            self._guess_start = now
            self.stage = "guess"
            self._guess_record_init()
            self._guess_confirmed = False
            self._guess_pending = None
            log(f"检测到猜图面板：先查模板库（已有 {len(self._guess_bank)} 套），库外用形状比对兜底")
        if self._guess_confirmed:
            return   # 已出现绿勾确认答对，只等弹窗自动关闭，不再点

        prep = self._guess_prepare(bgr)
        if not prep:
            self._save_guess_frame(bgr, extra={"case": "unknown"}, force=True)
            if now - self._guess_start >= 1.0:
                self.stop("猜图识别失败（中心轮廓或 4 个选项剪影提不出来），不盲点，停手交给你")
            return
        A, opts = prep

        # 1) 先查学过的模板库（几十种角色，每答对一个自动存一套）
        bank_hit = self._guess_bank_match(A, opts)
        if bank_hit:
            scores = bank_hit["scores"]
            best, second = scores[0], scores[1]
            margin = best["iou"] - second["iou"]
            source = "bank"
            bank_name = bank_hit["name"]
            note = f"模板 {bank_name} 中心IoU {bank_hit['center_iou']:.2f}"
        else:
            # 2) 库外：形状比对兜底（正确选项 IoU 约 0.7~0.9，其余约 0.45~0.55）
            scores = []
            for o in opts:
                iou, _sh = self._mask_iou(A, o["mask"])
                scores.append({"index": o["index"], "iou": iou, "center": o["center"], "mask": o["mask"]})
            scores.sort(key=lambda d: -d["iou"])
            best, second = scores[0], scores[1]
            margin = best["iou"] - second["iou"]
            source = "shape"
            bank_name = None
            note = "库外·形状比对"

        arr = [0.0] * 4
        for s in scores:
            arr[s["index"]] = round(s["iou"], 3)
        self._save_guess_frame(bgr, extra={
            "case": "candidate", "source": source, "bank_name": bank_name,
            "iou_by_option": arr, "choice": best["index"] + 1,
            "best_iou": round(best["iou"], 3), "margin": round(margin, 3)})
        if now - self._guess_start < 0.30:
            return
        if source == "shape" and (best["iou"] < self.GUESS_MIN_IOU or margin < self.GUESS_MIN_MARGIN):
            self._save_guess_frame(bgr, extra={"case": "ambiguous", "iou_by_option": arr}, force=True)
            self.stop(f"猜图不确定（模板库没有该图）：4 个选项 IoU={arr}，最高第{best['index']+1}个({best['iou']:.2f})"
                      f" 领先不足（余量 {margin:.2f}），不盲点，停手交给你")
            return

        cx, cy = best["center"]
        log(f"猜图[{note}]：选项得分={arr} → 选第{best['index']+1}个"
            f"（最高 {best['iou']:.3f}，领先 {margin:.3f}）点击@({cx},{cy})")
        self._guess_pending = (A, best["mask"])
        ok = self.click(cx, cy, f"guess:选第{best['index']+1}:{source}:{best['iou']:.2f}")
        if not ok:
            log("猜图选项点击被遮挡/失败，下一拍重试")
            return

        # 点击后轮询最多 3s：选项格变灰+绿勾=答对；弹窗关闭=完成
        confirmed = False
        closed = False
        t_end = time.time() + 3.0
        while time.time() < t_end:
            time.sleep(0.25)
            im2 = gw.grab_bgr(self.hwnd)
            if im2 is None:
                continue
            if not confirmed and self._guess_tile_marked(im2, best["index"]):
                confirmed = True
                self._guess_confirmed = True
                self._save_guess_frame(im2, extra={"case": "confirmed_tick",
                                                   "choice": best["index"] + 1}, force=True)
                log(f"猜图点第{best['index']+1}个后出现绿勾，确认答对，等弹窗自动关闭")
                if self._guess_pending is not None:
                    nm = self._guess_register(*self._guess_pending)
                    if nm:
                        log(f"猜图模板已入库：{nm}（共 {len(self._guess_bank)} 套，下次同角色直接查模板）")
                t_end = time.time() + 3.0
            if not self._guess_panel_present(im2, allow_marked=True):
                closed = True
                break
        if closed:
            log(f"猜图点第{best['index']+1}个答对完成（弹窗已关闭）")
            self.in_guess = False
            self._guess_rec = None
            self._guess_confirmed = False
            self._guess_pending = None
            self.stage = "auto"
            self.last_action_ts = time.time()
            return
        if confirmed:
            log(f"猜图第{best['index']+1}个已确认答对（绿勾），弹窗还没关，继续等不重复点击")
            return
        im3 = gw.grab_bgr(self.hwnd)
        if im3 is not None:
            self._save_guess_frame(im3, extra={"case": "after_click_no_tick",
                                               "choice": best["index"] + 1}, force=True)
        self._guess_pending = None
        self.stop(f"猜图点了第{best['index']+1}个（得分 {best['iou']:.2f}）后 3 秒内没出现绿勾，"
                  f"不确定是否点对，不再盲点，停手交给你")

    # ---------------- 主状态机 ----------------
    def tick(self) -> None:
        now = time.time()
        if self.stage == "done":
            self._tick_done(now)
            return
        if not self.act_enabled:
            if now - self._last_wait_log > 3.0:
                self._last_wait_log = now
                log("F9 暂停中…（F9 恢复，END 退出）")
            return
        if not self.bind():
            if now - self._last_wait_log > 3.0:
                self._last_wait_log = now
                log("未找到 MuMu 设备窗口（请确认模拟器已启动）")
            return
        if not self.size_ok():
            return
        if not self.user_idle():
            return

        bgr = gw.grab_bgr(self.hwnd)
        if bgr is None:
            if now - self._last_wait_log > 3.0:
                self._last_wait_log = now
                log("抓帧失败，等待重试")
            return

        # 找东西面板已消失（用户手动点完/超时）：立刻补 closed 帧并学习，别被后面的红按钮规则拖迟
        if self.in_find and not finditem.detect_panel(bgr)[0]:
            rec_f = self._find_rec
            if rec_f is not None:
                self._save_find_frame(bgr, extra={"kind": "closed", "case": "closed"}, force=True)
                self._learn_find_session(rec_f)
            self.in_find = False
            self.find = self._new_find()
            self._find_rec = None
            log("找东西弹窗已消失")

        # 规则 0a：找东西失败弹窗（右红「再来一次」+左蓝「我休息一下」+失败文案）→ 只点右红重开
        _reds0 = dialog.detect_red_buttons(bgr)
        if _reds0 and any(int(b["center"][1]) >= 590 for b in _reds0):
            if self._try_find_retry(bgr, now):
                return
        # 规则 0b（用户钦定）：见到红色按钮就点击（dialog.detect_red_buttons，多红取最右）
        if self._try_click_red(bgr, now):
            return
        # 规则 1：战斗回合 → 等待结束（照搬师门项目 battle.detect_bgr 双锚点模板：回合横幅/精灵头像）
        binfo = battle.detect_bgr(bgr)
        if binfo["is_battle"]:
            if not self.in_battle:
                self.in_battle = True
                self._battle_log_ts = now
                log(f"检测到战斗画面（round={binfo['score_round']} elf={binfo['score_elf']} "
                    f"source={binfo['source']}），等待战斗结束")
            elif now - self._battle_log_ts > 8.0:
                self._battle_log_ts = now
                log("战斗中，等待战斗结束…")
            self.stage = "battle"
            return
        if self.in_battle:
            self.in_battle = False
            self.stage = "auto"
            self.task_card_clicks = 0
            log("战斗画面消失（战斗结束），继续看画面")
            time.sleep(0.4)
            return
        # 规则 2a：猜图（结构判定：中间轮廓剪影 + 下方 4 个选项方格；不依赖横幅标题/图样模板）
        if self.in_guess:
            if self._guess_panel_present(bgr, allow_marked=self._guess_confirmed):
                if not self._guess_confirmed:
                    self._tick_guess(bgr, now)
                return
            self.in_guess = False
            self._guess_rec = None
            self._guess_confirmed = False
            log("猜图弹窗已消失")
        if self._guess_panel_present(bgr):
            self._tick_guess(bgr, now)
            return
        # 规则 2b：拼图弹窗（顶部横幅同款，标题 OCR 区分：拼图去 2x2 归位）
        if self.in_puzzle:
            if puzzle.detect_puzzle(bgr)[0]:
                self._tick_puzzle(bgr, now)
                return
            self.in_puzzle = False
            self.puz = self._new_puz()
            log("拼图弹窗已消失")
        if puzzle.detect_puzzle(bgr)[0]:
            if "猜" in self._guess_title_text(bgr):
                self._tick_guess(bgr, now)
                return
            self._tick_puzzle(bgr, now)
            return
        # 规则 3：找东西面板（参照师门项目：OCR 目标 + 图标打分≥阈值才点；动态网格滚动下翻；点击后 OCR 复核）
        if finditem.detect_panel(bgr)[0]:
            self._tick_find(bgr, now)
            return
        if self.in_find:
            rec = self._find_rec
            if rec is not None:
                self._save_find_frame(bgr, extra={"kind": "closed", "case": "closed"}, force=True)
                self._learn_find_session(rec)
            self.in_find = False
            self.find = self._new_find()
            self._find_rec = None
            log("找东西弹窗已消失")
        # 刚点过任何东西：给 2 秒加载宽限，别急着判"不明白"
        if now - self.last_action_ts < 1.8:
            return
        # 已知画面 1：任务面板（滚轮找帮派任务卡片）
        lines = self.panel_lines(bgr)
        if self.is_task_panel(lines):
            self._tick_task_panel(bgr, lines, now)
            return
        # 已知画面 2：主页/底部导航（点任务）
        self._tick_nav(bgr, now)

    def _try_click_red(self, bgr, now: float):
        """见到红色按钮就点击（照搬师门 dialog_runner 规则：多红按钮取最右侧）。

        同一画面连点同一红按钮 3 次仍没变化 -> 停手（不明白，存图交人）。
        返回 True 表示本拍已点击或正在冷却。
        """
        reds = dialog.detect_red_buttons(bgr)
        if not reds:
            self._red_same = 0
            self._red_last_key = None
            return False
        pick = max(reds, key=lambda b: b["center"][0])
        cx, cy = int(pick["center"][0]), int(pick["center"][1])
        if now - self._last_red_click_ts < 0.9:
            return True
        ok = self.click(cx, cy, "red:见红按钮就点")
        self._last_red_click_ts = now
        if not ok:
            self._red_fail += 1
            log(f"红色按钮 @({cx},{cy}) 被遮挡/点击失败（连续{self._red_fail}次），请确认 MuMu 窗口露出来")
            if self._red_fail >= 5:
                self.stop("点击红色按钮连续 5 次被遮挡/失败（MuMu 窗口可能被别的窗口盖住），停手交给你")
            return True
        self._red_fail = 0
        key = (cx, cy)
        sig = self.panel_sig(bgr)
        # 同一画面连点同一红按钮 3 次仍没变化 -> 停手（只统计真正点成功的）
        if self._red_last_key == key and self._red_last_sig is not None and \
                float(np.abs(sig - self._red_last_sig).mean()) < 1.2:
            self._red_same += 1
        else:
            self._red_same = 0
        self._red_last_key = key
        self._red_last_sig = sig
        if self._red_same >= 3:
            self.stop(f"红色按钮 @({cx},{cy}) 连点 3 次画面没变化，不明白，停手交给你")
            return True
        log(f"见到红色按钮 @({cx},{cy})（共{len(reds)}个红块，取最右，面积 {pick['area']}）→ 已点击")
        time.sleep(0.65)
        return True

    def _tick_nav(self, bgr, now: float) -> None:
        if self.stage == "task":
            # 画面离开任务面板（可能用户切走了），回到导航逻辑
            self.stage = "nav"
            self.scrolled_top = False
            self.scrolls = 0
            self.stuck = 0
            self.last_sig = None

        nav = self.nav_lines(bgr)
        if self.attempt_nav >= 4:
            self.stop("点了 4 次底部「任务」仍没打开任务面板")
            return

        # 底部出现取消/返回/休息等：不是主页，绝不点
        for s, cx, cy, sc in nav:
            if any(w in s for w in NAV_FORBID):
                self.stop(f"底部出现「{s}」等非主页按钮，不乱点")
                return

        task_btn = None
        for s, cx, cy, sc in nav:
            if self._is_task_word(s) and len(s) <= 6 and sc >= 0.5 and 160 <= cx <= 315 and cy >= 672:
                task_btn = (s, cx, cy, sc)
                break
        if task_btn is not None:
            s, cx, cy, sc = task_btn
            ok = self.click(cx, cy, "nav:任务")
            if not ok:
                log(f"底部「任务」({cx},{cy}) 被遮挡/点击失败，下一拍重试")
                return
            self.attempt_nav += 1
            self.nav_click_ts = time.time()
            log(f"{'重新' if self.attempt_nav > 1 else ''}点击底部「任务」@({cx},{cy})（OCR「{s}」{sc:.2f}，第{self.attempt_nav}次）")
            time.sleep(0.5)
            return

        if any(any(k in s for k in NAV_MARKERS) for s, *_ in nav):
            cx, cy = NAV_TASK_POS
            ok = self.click(cx, cy, "nav:任务(固定坐标)")
            if not ok:
                log(f"底部「任务」兜底坐标({cx},{cy}) 被遮挡/点击失败，下一拍重试")
                return
            self.attempt_nav += 1
            self.nav_click_ts = time.time()
            log(f"点击底部「任务」固定坐标 @({cx},{cy})（底部导航已识别，第{self.attempt_nav}次）")
            time.sleep(0.5)
            return

        # 刚操作过还在加载：给 2 秒宽限，不要立刻判"不明白"
        if self.nav_click_ts and (now - self.nav_click_ts) < 2.5:
            return
        if now - self.last_action_ts < 2.0:
            return
        self.stop("不明白当前画面：既没有红色按钮，也不是任务面板/主页导航，停手交给你（见现场图）")

    def _tick_task_panel(self, bgr, lines, now: float) -> None:
        self.stage = "task"
        # A. 刚进任务面板：先滚回顶部，确保从第一屏往下找
        if not self.scrolled_top:
            for i in range(SCROLL_TO_TOP_TIMES):
                self.wheel(SCROLL_POS[0], SCROLL_POS[1], 3, "task:scroll_top")
                time.sleep(0.28)
            self.scrolled_top = True
            self.scrolls = 0
            self.stuck = 0
            self.last_sig = None
            time.sleep(0.35)
            log("已进入任务面板，先向上滚回顶部，开始向下找「帮派任务」")
            return

        # B. 当前屏找「帮派任务」
        hit = self.find_target(lines)
        if hit is not None:
            if self.task_card_clicks >= 4:
                self.stop("帮派任务卡片已点 4 次还在重复回到任务面板，不明白，停手交给你")
                return
            s, cx, cy, sc = hit
            ok = self.click(cx, cy, "task:帮派任务")
            if not ok:
                log(f"找到「{s}」@({cx},{cy}) 但点击被遮挡/失败，下一拍重试")
                return
            self.task_card_clicks += 1
            time.sleep(0.7)
            self.still("_gang_after_click")
            self.stage = "auto"   # 下一步见到红按钮就点；没红按钮且不认识就停手
            log(f"找到并点击「{s}」@({cx},{cy})（OCR {sc:.2f}）：看新画面，有红按钮就点")
            return

        # C. 没找到 -> 滚轮向下翻一屏再找；画面不动=到底
        if self.scrolls >= MAX_SCROLLS:
            self.stop(f"向下滚了 {MAX_SCROLLS} 次仍没找到帮派任务")
            return
        sig_before = self.panel_sig(bgr)
        if not self.wheel(SCROLL_POS[0], SCROLL_POS[1], SCROLL_NOTCHES, "task:scroll_down"):
            log(f"滚轮落点({SCROLL_POS[0]},{SCROLL_POS[1]}) 被遮挡/失败，下一拍重试")
            return
        self.scrolls += 1
        time.sleep(SCROLL_WAIT)
        bgr2 = gw.grab_bgr(self.hwnd)
        if bgr2 is None:
            return
        sig_after = self.panel_sig(bgr2)
        diff = float(np.abs(sig_after - sig_before).mean())
        if diff < 1.2:
            self.stuck += 1
        else:
            self.stuck = 0
        visible_txt = "、".join(s for s, _, cy, _ in lines if 160 <= cy <= 610)[:80]
        log(f"当前屏未找到帮派任务，向下滚轮第{self.scrolls}次（画面变化 {diff:.2f}）"
            + (f"；本屏文字: {visible_txt}" if visible_txt else "；本屏无文字"))
        if self.stuck >= 2:
            self.stop(f"滚轮下翻 {self.scrolls} 次画面不再变化（到底），仍没找到帮派任务")


def dry_run() -> int:
    t = gw.bind_target()
    if not t:
        print("未找到 MuMu 设备窗口（mumunxdevice / 标题含「安卓设备」）")
        return 1
    hwnd = t["hwnd"]
    print(f"绑定: {t['title']} PID {t['pid']} 客户区 {t['client']['w']}x{t['client']['h']}")
    bgr = gw.grab_bgr(hwnd)
    if bgr is None:
        print("抓帧失败")
        return 1
    p = os.path.join(ROOT, "_gang_dry.png")
    gw.save_png(p, bgr)
    print(f"抓帧 {bgr.shape[1]}x{bgr.shape[0]} 已存 {p}")
    lines = GangAssistant.panel_lines(bgr)
    nav = GangAssistant.nav_lines(bgr)
    print(f"任务面板识别: {'是' if GangAssistant.is_task_panel(lines) else '否'}")
    print("面板区 OCR:")
    for it in lines:
        print("   ", it)
    print("帮派命中:", GangAssistant.find_target(lines))
    print("底部导航 OCR:")
    for it in nav:
        print("   ", it)
    reds = dialog.detect_red_buttons(bgr)
    print("底部红按钮:", [(int(b["center"][0]), int(b["center"][1]), b["area"]) for b in reds])
    print("战斗画面:", battle.detect_bgr(bgr))
    pdet = puzzle.detect_puzzle(bgr)
    print("拼图弹窗:", pdet)
    if pdet[0]:
        tiles = puzzle.extract_tiles(bgr)
        br = puzzle.match_bank(tiles) if tiles and all(t is not None for t in tiles) else None
        print("拼图库匹配:", None if br is None else (br["name"], br["goal"]))
        print("拼图留白几何:", puzzle.solve_layout(bgr))
    fdet = finditem.detect_panel(bgr)
    print("找东西面板:", fdet)
    if fdet[0]:
        print("找东西目标:", finditem.read_target_fast(bgr))
        print("找东西格子数:", len(finditem.grid_cells(bgr)))
    print("找东西失败再来一次:", GangAssistant._find_retry_button(bgr))
    if pdet[0]:
        print("横幅标题OCR:", GangAssistant._guess_title_text(bgr))
        gs = GangAssistant(act=False)._guess_scores(bgr)
        print("猜图比对(IoU):", None if gs is None else [(s["index"] + 1, round(s["iou"], 3), s["center"]) for s in gs])
    return 0


def _move_own_console() -> None:
    """把控制台窗口挪到屏幕右侧，别盖住 MuMu（否则点击会被判定遮挡）。"""
    try:
        h = ctypes.windll.kernel32.GetConsoleWindow()
        if not h:
            return
        sw = _user32.GetSystemMetrics(0)
        x = 620 if sw >= 1180 else max(0, sw - 470)
        _user32.MoveWindow(h, x, 30, 480, 380, True)
    except Exception:
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description="梦幻口袋版 · 帮派任务助手（主页→任务→滚轮找帮派任务→点击）")
    ap.add_argument("--dry", action="store_true", help="只抓帧做 OCR 诊断，不点击不滚轮")
    ap.add_argument("--no-act", action="store_true", help="只观察不操作")
    ap.add_argument("--once", action="store_true", help="只走一次：执行完这一步立即退出")
    args = ap.parse_args()

    if args.dry:
        return dry_run()

    mutex = _k32.CreateMutexW(None, False, MUTEX_NAME)
    if _k32.GetLastError() == ERROR_ALREADY_EXISTS:
        log("已有帮派任务助手实例在运行，本实例退出")
        return 0

    app = GangAssistant(act=not args.no_act)
    app.start_mouse_watch()
    finditem.warmup_find_cnn()
    gang_learner.set_logger(log)
    _move_own_console()
    log(f"帮派任务助手启动（自动={'开启' if app.act_enabled else '暂停(--no-act)'}）"
        f" F8重试 / F9暂停恢复 / END退出")
    try:
        while not app.quit_flag:
            app.poll_input()
            app.tick()
            if args.once and app.stage == "done":
                break
            time.sleep(0.25)
    except KeyboardInterrupt:
        log("Ctrl+C 退出")
    finally:
        try:
            _k32.CloseHandle(app.mutex or mutex)
        except Exception:
            pass
    # 单次模式结果
    if app.stage == "done":
        log(f"结束：{app.done_reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())