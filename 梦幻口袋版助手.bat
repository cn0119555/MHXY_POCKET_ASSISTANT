@echo off
powershell -NoProfile -WindowStyle Hidden -Command "Add-Type -Name W -Namespace N -MemberDefinition '[DllImport(\"kernel32.dll\")]public static extern System.IntPtr GetConsoleWindow();[DllImport(\"user32.dll\")]public static extern bool ShowWindow(System.IntPtr h,int n);';[N.W]::ShowWindow([N.W]::GetConsoleWindow(),0)" >nul 2>&1
chcp 65001 >nul
cd /d "%~dp0"
start "" "C:\Users\Administrator\AppData\Local\Programs\Python\Python312\pythonw.exe" -X utf8 "%~dp0梦幻口袋版助手_启动器.py"
exit
