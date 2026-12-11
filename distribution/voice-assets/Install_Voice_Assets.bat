@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "AYAKA_VOICE_ROOT=%~dp0"
set "AYAKA_VOICE_INTERACTIVE=1"
if not "%~1"=="" (
  set "AYAKA_VOICE_ROOT=%~f1"
  set "AYAKA_VOICE_INTERACTIVE=0"
)
set "AYAKA_VOICE_PY=%AYAKA_VOICE_ROOT%\Genshin_bert\bertvenv\python.exe"
if not exist "%AYAKA_VOICE_ROOT%\Start_AYAKA.bat" goto wrong_root
if not exist "%AYAKA_VOICE_PY%" goto no_runtime
"%AYAKA_VOICE_PY%" -I -B -X utf8 "%~dp0install_voice_assets.py" --target "%AYAKA_VOICE_ROOT%\." --cache "%~dp0AYAKA-downloads\voice-assets" --manifest "%~dp0VoiceAssets.json"
set "AYAKA_VOICE_EXIT=%ERRORLEVEL%"
if "%AYAKA_VOICE_INTERACTIVE%"=="1" pause
exit /b %AYAKA_VOICE_EXIT%

:wrong_root
echo [ERROR] Put the contents of this repair ZIP beside Start_AYAKA.bat.
if "%AYAKA_VOICE_INTERACTIVE%"=="1" pause
exit /b 1

:no_runtime
echo [ERROR] Voice Python is missing. Install the CPU or NVIDIA runtime first.
if "%AYAKA_VOICE_INTERACTIVE%"=="1" pause
exit /b 1
