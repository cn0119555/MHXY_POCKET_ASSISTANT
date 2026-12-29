# -*- coding: utf-8 -*-
"""梦幻西游口袋版 · 助手控制台（师门协同助手 + 帮派任务助手 合并到一个 UI）。"""
import os
import subprocess
import sys
import time
import tkinter as tk
from tkinter import messagebox, scrolledtext

import psutil

ROOT_SM = r"D:\MHXY_RECORDER"
ROOT_GANG = r"D:\MHXY_GANG_ASSISTANT"
BAT_SM = os.path.join(ROOT_SM, "启动协同助手_显示窗口.bat")
BAT_GANG = os.path.join(ROOT_GANG, "启动帮派助手.bat")
LOG_SM = os.path.join(ROOT_SM, "coop_assistant.log")
LOG_GANG = os.path.join(ROOT_GANG, "gang_assistant.log")

SM_KEYS = ("coop_assistant.py", "_coop_console.py", "启动协同助手")
GANG_KEYS = ("gang_assistant.py", "启动帮派助手")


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
        self.title("助手")
        self.geometry("580x560")
        self.minsize(560, 500)
        try:
            self.tk.call("tk", "scaling", 1.2)
        except Exception:
            pass
        self._build_ui()
        self._tick()

    def _build_ui(self):
        pad = {"padx": 10, "pady": 6}
        tip = tk.Label(self, text="两个脚本合并控制：点「启动」开对应窗口，「停止」结束对应脚本。",
                       fg="#333", anchor="w")
        tip.pack(fill="x", **pad)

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
        py_exe = sys.executable
        if py_exe.lower().endswith("pythonw.exe"):
            cand = py_exe[:-len("pythonw.exe")] + "python.exe"
            if os.path.exists(cand):
                py_exe = cand
        try:
            subprocess.Popen(
                [py_exe, "-X", "utf8", script], cwd=cwd,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
            )
        except Exception as e:
            messagebox.showerror("启动失败", f"{name} 启动出错：\n{e!r}")
            return
        self.after(800, self._tick)

    def stop_tool(self, which):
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
        sm = find_pids(SM_KEYS)
        gang = find_pids(GANG_KEYS)
        self.lbl_sm.config(text=self._fmt_status(sm),
                           fg="#0a7d00" if sm else "#555555")
        self.lbl_gang.config(text=self._fmt_status(gang),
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