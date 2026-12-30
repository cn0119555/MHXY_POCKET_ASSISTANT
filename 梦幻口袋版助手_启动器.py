# -*- coding: utf-8 -*-
"""梦幻西游口袋版 · 助手控制台（师门协同助手 + 帮派任务助手 合并到一个 UI）。"""
import ctypes
from ctypes import wintypes as wt
import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, scrolledtext

import psutil

ROOT_SM = r"D:\MHXY_SHIMEN_ASSISTANT"
ROOT_GANG = r"D:\MHXY_GANG_ASSISTANT"
BAT_SM = os.path.join(ROOT_SM, "启动协同助手_显示窗口.bat")
BAT_GANG = os.path.join(ROOT_GANG, "启动帮派助手.bat")
LOG_SM = os.path.join(ROOT_SM, "coop_assistant.log")
LOG_GANG = os.path.join(ROOT_GANG, "gang_assistant.log")

SM_KEYS = ("coop_assistant.py", "_coop_console.py", "启动协同助手")
GANG_KEYS = ("gang_assistant.py", "启动帮派助手")
FIX_SIZE_SCRIPT = os.path.join(ROOT_SM, "fix_mumu_size.py")
STD_SIZE = (387, 728)
CRASH_LOG = {
    "sm": r"D:\MHXY_GANG_ASSISTANT\运行异常日志_师门.log",
    "gang": r"D:\MHXY_GANG_ASSISTANT\运行异常日志_帮派.log",
}

_user32 = ctypes.windll.user32
_user32.GetWindowRect.argtypes = [wt.HWND, ctypes.c_void_p]
_user32.GetClientRect.argtypes = [wt.HWND, ctypes.c_void_p]


class _RECT(ctypes.Structure):
    _fields_ = [("L", ctypes.c_long), ("T", ctypes.c_long),
                ("R", ctypes.c_long), ("B", ctypes.c_long)]


def find_mumu_client_size():
    """纯 ctypes 查找「MuMu安卓设备」窗口，返回 (hwnd, 客户区宽, 客户区高)。毫秒级，无黑窗。"""
    best = [0, 0, 0, 0]
    cb_t = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)

    def _cb(hwnd, _l):
        if not _user32.IsWindowVisible(hwnd):
            return True
        buf = ctypes.create_unicode_buffer(128)
        _user32.GetWindowTextW(hwnd, buf, 128)
        if "MuMu安卓设备" not in buf.value:
            return True
        r = _RECT()
        _user32.GetClientRect(wt.HWND(hwnd), ctypes.byref(r))
        w, h = r.R - r.L, r.B - r.T
        if w >= 100 and h >= 100 and w * h > best[3]:
            best[0], best[1], best[2], best[3] = hwnd, w, h, w * h
        return True

    _user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
    _user32.IsWindowVisible.argtypes = [wt.HWND]
    _user32.EnumWindows.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _user32.EnumWindows(cb_t(_cb), 0)
    return best[0], best[1], best[2]


def run_fix_size(tw, th):
    """调用项目现有的 fix_mumu_size.py 调整 MuMu 客户区尺寸（无窗口执行）。
    返回 (是否找到窗口并已尽量调好, 信息摘要)。"""
    py_exe = sys.executable
    if py_exe.lower().endswith("pythonw.exe"):
        cand = py_exe[:-len("pythonw.exe")] + "python.exe"
        if os.path.exists(cand):
            py_exe = cand
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        r = subprocess.run(
            [py_exe, "-X", "utf8", FIX_SIZE_SCRIPT, str(tw), str(th)],
            cwd=ROOT_SM, creationflags=flags, capture_output=True, text=True, timeout=20,
        )
        lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
        last = lines[-1] if lines else f"返回码 {r.returncode}"
        hwnd, cw, ch = find_mumu_client_size()
        if not hwnd or r.returncode == 2:
            return False, "未找到 MuMu安卓设备 窗口，请先打开模拟器"
        return (cw, ch) == (tw, th), last
    except Exception as e:
        return False, f"调整出错：{str(e)[:60]}"


def _proc_infos():
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            info = p.info
            cmd = info.get("cmdline") or []
            info["cmd"] = " ".join(str(x) for x in cmd)
            if info["cmd"]:
                out.append(info)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def find_pids(keys):
    pids = []
    for info in _proc_infos():
        cmd = info["cmd"]
        if any(k in cmd for k in keys):
            pids.append(info)
    return pids


class Launcher(tk.Tk):
    def __init__(self):
        super().__init__()
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
        self.title("助手")
        self.geometry("620x665")
        self.minsize(580, 580)
        try:
            self.tk.call("tk", "scaling", 1.2)
        except Exception:
            pass
        self.target_w_var = tk.StringVar(value=str(STD_SIZE[0]))
        self.target_h_var = tk.StringVar(value=str(STD_SIZE[1]))
        self.auto_size_var = tk.BooleanVar(value=True)
        self.managed = {"sm": None, "gang": None}
        self._status_notes = {"sm": ("", 0.0), "gang": ("", 0.0)}
        self._build_ui()
        self._tick()

    def _build_ui(self):
        pad = {"padx": 10, "pady": 6}
        tip = tk.Label(self, text="两个脚本合并控制：点「启动」后台运行脚本，「停止」结束对应脚本。",
                       fg="#333", anchor="w")
        tip.pack(fill="x", **pad)

        # 窗口尺寸
        fw = tk.LabelFrame(self, text=" 窗口尺寸（MuMu安卓设备，标定标准 387×728） ", padx=8, pady=6)
        fw.pack(fill="x", **pad)
        self.lbl_size = tk.Label(fw, text="当前：检测中…", anchor="w", font=("Microsoft YaHei", 10, "bold"))
        self.lbl_size.grid(row=0, column=0, columnspan=4, sticky="w")
        tk.Label(fw, text="目标客户区：").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ent_f = tk.Frame(fw)
        ent_f.grid(row=1, column=1, sticky="w", pady=(6, 0))
        tk.Entry(ent_f, textvariable=self.target_w_var, width=5).pack(side="left")
        tk.Label(ent_f, text=" × ").pack(side="left")
        tk.Entry(ent_f, textvariable=self.target_h_var, width=5).pack(side="left")
        tk.Button(fw, text="立即调整", width=10, command=self.fix_window_now).grid(row=1, column=2, sticky="w", padx=(12, 0), pady=(6, 0))
        tk.Checkbutton(fw, text="启动时自动调整", variable=self.auto_size_var).grid(row=1, column=3, sticky="w", padx=(12, 0), pady=(6, 0))
        self.lbl_size_msg = tk.Label(fw, text="", anchor="w", fg="#0a7d00")
        self.lbl_size_msg.grid(row=2, column=0, columnspan=4, sticky="w", pady=(4, 0))

        # 师门
        f1 = tk.LabelFrame(self, text=" 师门协同助手（师门 / 签到 / 拼图 / 找物品） ", padx=8, pady=8)
        f1.pack(fill="x", **pad)
        self.lbl_sm = tk.Label(f1, text="状态：检测中…", anchor="w", font=("Microsoft YaHei", 10, "bold"))
        self.lbl_sm.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        self.btn_sm_start = tk.Button(f1, text="启动（无窗口）", width=18, height=1,
                                      command=lambda: self.start_tool("sm"))
        self.btn_sm_start.grid(row=1, column=0, sticky="w")
        self.btn_sm_stop = tk.Button(f1, text="停止师门", width=14, command=lambda: self.stop_tool("sm"))
        self.btn_sm_stop.grid(row=1, column=1, sticky="w", padx=(10, 0))
        f1.columnconfigure(0, weight=1)

        # 帮派
        f2 = tk.LabelFrame(self, text=" 帮派任务助手（任务 / 红按钮 / 战斗 / 拼图 / 找物品 / 猜图） ", padx=8, pady=8)
        f2.pack(fill="x", **pad)
        self.lbl_gang = tk.Label(f2, text="状态：检测中…", anchor="w", font=("Microsoft YaHei", 10, "bold"))
        self.lbl_gang.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        self.btn_gang_start = tk.Button(f2, text="启动（无窗口）", width=18, command=lambda: self.start_tool("gang"))
        self.btn_gang_start.grid(row=1, column=0, sticky="w")
        self.btn_gang_stop = tk.Button(f2, text="停止帮派", width=14, command=lambda: self.stop_tool("gang"))
        self.btn_gang_stop.grid(row=1, column=1, sticky="w", padx=(10, 0))
        f2.columnconfigure(0, weight=1)

        f3 = tk.Frame(self)
        f3.pack(fill="x", padx=10, pady=(0, 4))
        tk.Button(f3, text="全部停止", width=14, command=self.stop_all).pack(side="left")
        tk.Button(f3, text="打开师门目录", width=14,
                  command=lambda: os.startfile(ROOT_SM)).pack(side="left", padx=(10, 0))
        tk.Button(f3, text="打开帮派目录", width=14,
                  command=lambda: os.startfile(ROOT_GANG)).pack(side="left", padx=(10, 0))

        tk.Label(self, text="最近日志（每 2 秒刷新）：", anchor="w").pack(fill="x", padx=10)
        self.txt = scrolledtext.ScrolledText(self, height=12, font=("Consolas", 9), state="disabled")
        self.txt.pack(fill="both", expand=True, padx=10, pady=(0, 10))

    def start_tool(self, which):
        # 无窗口启动：直接运行目标 Python 脚本并加 CREATE_NO_WINDOW，
        # 不再经 cmd.exe 弹黑色控制台窗口；热键为 GetAsyncKeyState 全局轮询，不受影响。
        if which == "sm":
            script, cwd, keys, name = os.path.join(ROOT_SM, "coop_assistant.py"), ROOT_SM, SM_KEYS, "师门协同助手"
        else:
            script, cwd, keys, name = os.path.join(ROOT_GANG, "gang_assistant.py"), ROOT_GANG, GANG_KEYS, "帮派任务助手"
        if find_pids(keys):
            messagebox.showinfo("提示", f"{name} 已在运行，无需重复启动。")
            return
        if not os.path.exists(script):
            messagebox.showerror("启动失败", f"找不到脚本：\n{script}")
            return
        # 启动前先按标准客户区尺寸把游戏窗口调好（同步完成后再拉脚本，防止前几张截图错位）
        if self.auto_size_var.get():
            tw, th = self._target_size()
            self.lbl_size_msg.config(text=f"正在调整窗口尺寸到 {tw}×{th}…", fg="#333333")
            self.update_idletasks()
            ok, msg = run_fix_size(tw, th)
            self.lbl_size_msg.config(text=msg, fg="#0a7d00" if ok else "#b26a00")
        try:
            proc = self._spawn_hidden_python(script, cwd, CRASH_LOG[which])
        except Exception as e:
            messagebox.showerror("启动失败", f"{name} 启动出错：\n{e!r}")
            return
        now = time.time()
        self.managed[which] = {
            "proc": proc, "script": script, "cwd": cwd, "name": name,
            "intentional_stop": False, "starts": [now], "giveup": False,
        }
        self._status_notes[which] = (f"启动器托管中 PID {proc.pid}，异常退出将自动重启", now + 20)
        # 启动后 4 秒后台再复查一次尺寸，防模拟器启动游戏时又弹回非标准大小
        self.after(4000, lambda: self.fix_window_now(background_only=True))
        self.after(800, self._tick)

    def _spawn_hidden_python(self, script, cwd, crash_log):
        """以无窗口方式启动脚本，同时把 stdout/stderr 和 faulthandler 输出全部落到文件。"""
        py_exe = sys.executable
        if py_exe.lower().endswith("pythonw.exe"):
            cand = py_exe[:-len("pythonw.exe")] + "python.exe"
            if os.path.exists(cand):
                py_exe = cand
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        fh = open(crash_log, "ab", buffering=0)
        try:
            fh.write(f"\n===== [{ts}] 启动 {script} =====\n".encode("utf-8"))
            proc = subprocess.Popen(
                [py_exe, "-u", "-X", "utf8", "-X", "faulthandler", script],
                cwd=cwd, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                close_fds=True,
            )
            return proc
        finally:
            fh.close()

    def _watchdog_check(self):
        """总控启动的子脚本若非人为停止而异常退出（rc!=0），自动拉起并把退出码写入异常日志。"""
        now = time.time()
        for which, m in list(self.managed.items()):
            if not m or m.get("intentional_stop") or m.get("giveup"):
                continue
            rc = m["proc"].poll()
            if rc is None:
                continue
            # 正常退出（如按 END 优雅退出、互斥量命中已有实例）不自动重启
            if rc == 0:
                m["giveup"] = True
                self._status_notes[which] = ("脚本已正常退出（退出码 0）", now + 30)
                continue
            # 统计 10 分钟内的拉起次数，防死循环狂启
            m["starts"] = [t for t in m.get("starts", []) if now - t < 600]
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            if len(m["starts"]) >= 6:
                m["giveup"] = True
                note = f"异常退出(rc={rc})，10分钟内已重启{len(m['starts'])}次仍退出，停止自动拉起"
                self._status_notes[which] = (note, now + 600)
            else:
                m["starts"].append(now)
                note = f"异常退出(rc={rc})，已自动重启（第{len(m['starts'])}次）"
                self._status_notes[which] = (note, now + 90)
            try:
                with open(CRASH_LOG[which], "a", encoding="utf-8") as lf:
                    lf.write(f"\n[{ts}] [总控守护] 进程异常退出 rc={rc} -> {note}\n")
            except Exception:
                pass
            if not m["giveup"]:
                try:
                    m["proc"] = self._spawn_hidden_python(m["script"], m["cwd"], CRASH_LOG[which])
                except Exception as e:
                    m["giveup"] = True
                    self._status_notes[which] = (f"自动重启失败：{str(e)[:40]}", now + 120)

    def _target_size(self):
        try:
            tw = int(self.target_w_var.get().strip())
            th = int(self.target_h_var.get().strip())
            if tw >= 200 and th >= 200:
                return tw, th
        except Exception:
            pass
        return STD_SIZE

    def fix_window_now(self, background_only=False):
        tw, th = self._target_size()

        def _job():
            ok, msg = run_fix_size(tw, th)
            def _done():
                self.lbl_size_msg.config(text=msg, fg="#0a7d00" if ok else "#b26a00")
                self._update_size_label()
            self.after(0, _done)

        if not background_only:
            self.lbl_size_msg.config(text="正在调整窗口尺寸…", fg="#333333")
            self.update_idletasks()
        threading.Thread(target=_job, daemon=True).start()

    def _update_size_label(self):
        hwnd, w, h = find_mumu_client_size()
        if hwnd:
            tw, th = self._target_size()
            is_std = (w, h) == (tw, th)
            self.lbl_size.config(
                text=f"当前客户区：{w}×{h}（{'标准' if is_std else f'非标准，标准 {tw}×{th}'}）",
                fg="#0a7d00" if is_std else "#b26a00",
            )
        else:
            self.lbl_size.config(text="当前：未找到 MuMu安卓设备 窗口", fg="#888888")

    def stop_tool(self, which):
        if self.managed.get(which):
            self.managed[which]["intentional_stop"] = True
        self._status_notes[which] = ("已手动停止", time.time() + 20)
        keys = SM_KEYS if which == "sm" else GANG_KEYS
        procs = find_pids(keys)
        if not procs:
            self._tick()
            return
        for info in procs:
            try:
                psutil.Process(info["pid"]).kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        time.sleep(0.4)
        # 清理可能残留的同名 cmd 窗口
        for info in find_pids(keys):
            try:
                psutil.Process(info["pid"]).kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        self._tick()

    def stop_all(self):
        self.stop_tool("sm")
        self.stop_tool("gang")

    def _fmt_status(self, procs):
        if not procs:
            return "状态：未运行"
        py_pids = [str(p["pid"]) for p in procs if "python" in (p.get("name") or "").lower()]
        if py_pids:
            return f"状态：运行中（PID {', '.join(py_pids)}）"
        return f"状态：运行中（窗口 PID {procs[0]['pid']}）"

    def _read_tail(self, path, n=18):
        if not os.path.exists(path):
            return []
        try:
            with open(path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 12000))
                data = f.read().decode("utf-8", errors="replace").splitlines()
            return data[-n:]
        except Exception:
            return []

    def _tick(self):
        self._update_size_label()
        self._watchdog_check()
        now = time.time()
        sm = find_pids(SM_KEYS)
        gang = find_pids(GANG_KEYS)
        sm_text = self._fmt_status(sm)
        gang_text = self._fmt_status(gang)
        if self._status_notes["sm"][0] and now < self._status_notes["sm"][1]:
            sm_text += "  ·  " + self._status_notes["sm"][0]
        if self._status_notes["gang"][0] and now < self._status_notes["gang"][1]:
            gang_text += "  ·  " + self._status_notes["gang"][0]
        self.lbl_sm.config(text=sm_text,
                           fg="#0a7d00" if sm else "#555555")
        self.lbl_gang.config(text=gang_text,
                             fg="#0a7d00" if gang else "#555555")
        lines = []
        for tag, path in (("帮派", LOG_GANG), ("师门", LOG_SM)):
            tail = self._read_tail(path, 14)
            if tail:
                lines.append(f"—— {tag} ——")
                lines.extend(tail)
        lines = lines[-28:]
        self.txt.config(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.insert("end", "\n".join(lines) if lines else "暂无日志")
        self.txt.see("end")
        self.txt.config(state="disabled")
        self.after(2000, self._tick)


if __name__ == "__main__":
    Launcher().mainloop()