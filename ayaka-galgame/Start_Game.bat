@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title Ayaka Game Server

set "GAME_DIR=%~dp0"
set "PACKAGE_DIR=%~dp0.."
set "NODE_EXE=%PACKAGE_DIR%\runtime\node\node.exe"
if not defined AYAKA_PORT set "AYAKA_PORT=8737"

if not exist "%NODE_EXE%" for %%I in (node.exe) do set "NODE_EXE=%%~$PATH:I"
if not defined NODE_EXE goto no_node
"%NODE_EXE%" -e "process.exit(Number(process.versions.node.split('.')[0]) < 22 ? 1 : 0)"
if errorlevel 1 goto no_node
"%NODE_EXE%" -e "const p=process.env.AYAKA_PORT;process.exit(/^[1-9][0-9]{0,4}$/.test(p) && Number(p)<=65535 ? 0 : 1)"
if errorlevel 1 (
  echo [ERROR] AYAKA_PORT must be between 1 and 65535.
  goto failed
)
if not exist "%GAME_DIR%server.mjs" goto no_server

pushd "%GAME_DIR%" || goto bad_game_dir
call :dependencies
if errorlevel 1 (
  popd
  goto failed
)
if /I "%~1"=="--prepare" (
  popd
  exit /b 0
)
echo [AYAKA] Game server: http://127.0.0.1:%AYAKA_PORT%/ayaka-galgame/
"%NODE_EXE%" "%GAME_DIR%server.mjs"
set "SERVER_EXIT=%ERRORLEVEL%"
popd

if not "%SERVER_EXIT%"=="0" (
  echo.
  echo [ERROR] Game server exited with code %SERVER_EXIT%.
  echo This window will close in 10 seconds.
  timeout /t 10 /nobreak >nul
)
exit /b %SERVER_EXIT%

:no_node
echo [ERROR] Install Node.js 22 or newer from https://nodejs.org/
echo         Then open Start_AYAKA.bat again.
goto failed

:no_server
echo [ERROR] server.mjs was not found:
echo         %GAME_DIR%server.mjs
goto failed

:bad_game_dir
echo [ERROR] Cannot open the game directory:
echo         %GAME_DIR%

:failed
if /I not "%~1"=="--prepare" if /I not "%AYAKA_NO_BROWSER%"=="1" pause
exit /b 1

:dependencies
if exist "node_modules\@mediapipe\tasks-vision\vision_bundle.mjs" (
  if exist "vendor\three\build\three.module.js" exit /b 0
  if exist "node_modules\three\build\three.module.js" exit /b 0
)
where npm.cmd >nul 2>&1
if errorlevel 1 (
  echo [ERROR] npm is missing. Install Node.js 22 or newer with npm.
  exit /b 1
)
echo [AYAKA] Installing the pinned web dependencies on first start...
call npm.cmd ci --ignore-scripts --no-audit --no-fund
if errorlevel 1 exit /b 1
if not exist "node_modules\@mediapipe\tasks-vision\vision_bundle.mjs" exit /b 1
if not exist "node_modules\three\build\three.module.js" exit /b 1
exit /b 0

