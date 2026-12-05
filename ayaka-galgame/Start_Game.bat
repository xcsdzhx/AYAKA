@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title Ayaka Game Server

set "GAME_DIR=%~dp0"
set "PACKAGE_DIR=%~dp0.."
set "NODE_EXE=%PACKAGE_DIR%\runtime\node\node.exe"

if not exist "%NODE_EXE%" goto no_node
if not exist "%GAME_DIR%server.mjs" goto no_server

pushd "%GAME_DIR%" || goto bad_game_dir
echo [AYAKA] Game server: http://127.0.0.1:8737/ayaka-galgame/
"%NODE_EXE%" "%GAME_DIR%server.mjs"
set "SERVER_EXIT=%ERRORLEVEL%"
popd

if not "%SERVER_EXIT%"=="0" (
  echo.
  echo [ERROR] Game server exited with code %SERVER_EXIT%.
  echo This window will close in 10 seconds.
  timeout /t 10 /nobreak >nul
)
goto done

:no_node
echo [ERROR] Portable Node.js was not found:
echo         %NODE_EXE%
goto failed

:no_server
echo [ERROR] server.mjs was not found:
echo         %GAME_DIR%server.mjs
goto failed

:bad_game_dir
echo [ERROR] Cannot open the game directory:
echo         %GAME_DIR%

:failed
pause

:done
endlocal
