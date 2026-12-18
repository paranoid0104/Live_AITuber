@echo off
rem Runs setup-irodori.ps1 with the same arguments, e.g. scripts\setup-irodori.bat D:\Irodori-TTS
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup-irodori.ps1" %*
set "RC=%ERRORLEVEL%"
rem Keep the window open when started by double-click.
echo %CMDCMDLINE% | "%SystemRoot%\System32\find.exe" /i "/c" >nul && pause
exit /b %RC%
