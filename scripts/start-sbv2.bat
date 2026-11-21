@echo off
rem Runs start-sbv2.ps1 with the same arguments, e.g. scripts\start-sbv2.bat D:\Style-Bert-VITS2
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-sbv2.ps1" %*
set "RC=%ERRORLEVEL%"
rem Keep the window open when started by double-click.
echo %CMDCMDLINE% | "%SystemRoot%\System32\find.exe" /i "/c" >nul && pause
exit /b %RC%
