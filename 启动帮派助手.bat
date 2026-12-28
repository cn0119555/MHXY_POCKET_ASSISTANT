@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 梦幻西游帮派任务助手（F8重试  F9暂停  END退出）
"C:\Users\Administrator\AppData\Local\Programs\Python\Python312\python.exe" -X utf8 "%~dp0gang_assistant.py"
echo.
echo 帮派任务助手已退出
pause
