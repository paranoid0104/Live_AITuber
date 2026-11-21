@echo off
rem Runs setup-sbv2.ps1 with the same arguments, e.g. scripts\setup-sbv2.bat D:\Style-Bert-VITS2
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup-sbv2.ps1" %*
set "RC=%ERRORLEVEL%"
rem Keep the window open when started by double-click.
echo %CMDCMDLINE% | "%SystemRoot%\System32\find.exe" /i "/c" >nul && pause
exit /b %RC%
