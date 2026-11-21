@echo off
rem Runs stop.ps1 with the same arguments, e.g. scripts\stop.bat
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop.ps1" %*
set "RC=%ERRORLEVEL%"
rem Keep the window open when started by double-click.
echo %CMDCMDLINE% | "%SystemRoot%\System32\find.exe" /i "/c" >nul && pause
exit /b %RC%
