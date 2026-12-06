@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title Stop AYAKA

set "PACKAGE_DIR=%~dp0"
echo [AYAKA] Stopping the game and voice services launched from this folder...
powershell.exe -NoLogo -NoProfile -Command "$root=[IO.Path]::GetFullPath($env:PACKAGE_DIR); $scripts=@((Join-Path $root 'ayaka-galgame\server.mjs'),(Join-Path $root 'ayaka-tts\tts_server.py')); $filter='Name = {0}node.exe{0} OR Name = {0}python.exe{0}' -f [char]39; foreach($item in (Get-CimInstance Win32_Process -Filter $filter)){ foreach($script in $scripts){ $argument='{0}{1}{0}' -f [char]34,$script; if($item.CommandLine -and $item.CommandLine.IndexOf($argument,[StringComparison]::OrdinalIgnoreCase) -ge 0){ Stop-Process -Id $item.ProcessId; break } } }"

echo [AYAKA] Stop command completed.
ping 127.0.0.1 -n 3 >nul
endlocal
