@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title Stop AYAKA

set "PACKAGE_DIR=%~dp0"
echo [AYAKA] Stopping processes launched from this portable folder...
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "$root=[IO.Path]::GetFullPath('%PACKAGE_DIR%'); $items=@(Get-Process -Name node,python -ErrorAction SilentlyContinue); foreach($item in $items){ if($item.Path -and [IO.Path]::GetFullPath($item.Path).StartsWith($root,[StringComparison]::OrdinalIgnoreCase)){ Stop-Process -Id $item.Id -Force } }"

echo [AYAKA] Stop command completed.
ping 127.0.0.1 -n 3 >nul
endlocal
