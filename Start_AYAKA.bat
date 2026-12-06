@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title AYAKA Launcher

set "PACKAGE_DIR=%~dp0"
set "GAME_DIR=%PACKAGE_DIR%ayaka-galgame"
set "TTS_DIR=%PACKAGE_DIR%ayaka-tts"
if not defined AYAKA_PORT set "AYAKA_PORT=8737"
set "START_MODE="
if /I "%AYAKA_NO_BROWSER%"=="1" set "START_MODE=/B"

if not exist "%GAME_DIR%\Start_Game.bat" goto incomplete
call "%GAME_DIR%\Start_Game.bat" --prepare
if errorlevel 1 goto prepare_failed

if exist "%TTS_DIR%\start_tts.bat" if exist "%TTS_DIR%\gpu-runtime\python.exe" if exist "%PACKAGE_DIR%Genshin_bert\bertvenv\Lib\site-packages" if exist "%PACKAGE_DIR%Genshin_bert\models\Genshin_bert_v23.pth" if exist "%PACKAGE_DIR%Genshin_bert\models\config_new.json" (
  call :start_if_free 7863 "Ayaka Voice" "%TTS_DIR%" "%TTS_DIR%\start_tts.bat"
)
call :start_if_free "%AYAKA_PORT%" "Ayaka Game Server" "%GAME_DIR%" "%GAME_DIR%\Start_Game.bat"

echo [AYAKA] Waiting for the game server...
for /L %%I in (1,1,30) do (
  netstat -ano | findstr /R /C:"127\.0\.0\.1:%AYAKA_PORT% .*LISTENING" >nul
  if not errorlevel 1 goto ready
  ping 127.0.0.1 -n 2 >nul
)

echo [ERROR] The game server did not start within 30 seconds.
echo Check the "Ayaka Game Server" window for details.
if /I not "%AYAKA_NO_BROWSER%"=="1" pause
exit /b 1

:ready
if /I not "%AYAKA_NO_BROWSER%"=="1" start "" "http://127.0.0.1:%AYAKA_PORT%/ayaka-galgame/"
if /I "%AYAKA_NO_BROWSER%"=="1" (
  echo [AYAKA] Ready. Browser launch was disabled for this test.
) else (
  echo [AYAKA] Ready. The browser has been opened.
)
echo You may close this launcher window.
ping 127.0.0.1 -n 4 >nul
goto done

:start_if_free
netstat -ano | findstr /R /C:"127\.0\.0\.1:%~1 .*LISTENING" >nul
if not errorlevel 1 (
  echo [AYAKA] Port %~1 is already running; reusing it.
  exit /b 0
)
start "%~2" %START_MODE% /D "%~3" cmd.exe /D /C call "%~4"
exit /b 0

:incomplete
echo [ERROR] The package is incomplete or its subfolders were moved.
echo Keep every folder under: %PACKAGE_DIR%
if /I not "%AYAKA_NO_BROWSER%"=="1" pause
exit /b 1

:prepare_failed
echo [ERROR] Could not prepare the game. See the message above.
if /I not "%AYAKA_NO_BROWSER%"=="1" pause
exit /b 1

:done
endlocal
