@echo off
chcp 65001 >nul
title 恢复MuMu窗口尺寸到387x728
"C:\Users\Administrator\AppData\Local\Programs\Python\Python312\python.exe" "D:\MHXY_RECORDER\fix_mumu_size.py" %*
echo.
pause
