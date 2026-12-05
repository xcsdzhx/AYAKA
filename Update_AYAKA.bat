@echo off
setlocal EnableExtensions DisableDelayedExpansion
start "" powershell.exe -NoLogo -NoProfile -WindowStyle Hidden -STA -ExecutionPolicy Bypass -File "%~dp0updater\UpdateAssistant.ps1" -TargetPath "%~dp0." -View Install
endlocal
