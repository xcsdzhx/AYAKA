@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title Ayaka Voice

set "TTS_DIR=%~dp0"
set "PACKAGE_DIR=%~dp0.."
set "GENSHIN_BERT_DIR=%PACKAGE_DIR%\Genshin_bert"
set "GPU_PY=%TTS_DIR%gpu-runtime\python.exe"
set "BERT_ENV=%GENSHIN_BERT_DIR%\bertvenv"

set "PYTHONHOME=%BERT_ENV%"
set "PATH=%TTS_DIR%gpu-runtime;%BERT_ENV%\Library\bin;%BERT_ENV%;%BERT_ENV%\Scripts;%PATH%"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"

set "AYAKA_TTS_DEVICE=auto"
set "AYAKA_TTS_GPU_DUTY=45"
set "AYAKA_TTS_GPU_CHUNK=18"
set "AYAKA_TTS_GPU_YIELD_MS=60"
set "AYAKA_TTS_BERT_DEVICE=auto"
set "AYAKA_TTS_CPU_THREADS=6"
rem A 1.03 length multiplier slightly slows speech without changing pitch.
set "AYAKA_TTS_LENGTH_MULTIPLIER=1.03"

if not exist "%GPU_PY%" goto no_runtime
if not exist "%BERT_ENV%" goto no_bert_env
if not exist "%GENSHIN_BERT_DIR%\models\Genshin_bert_v23.pth" goto no_model
if not exist "%TTS_DIR%tts_server.py" goto no_server

pushd "%TTS_DIR%" || goto bad_tts_dir
echo [AYAKA] Loading the portable voice model on port 7863...
echo [AYAKA] The first start may take a while.
"%GPU_PY%" -B "%TTS_DIR%tts_server.py" --port 7863
set "TTS_EXIT=%ERRORLEVEL%"
popd
if not "%TTS_EXIT%"=="0" (
  echo [ERROR] Voice service exited with code %TTS_EXIT%.
  timeout /t 10 /nobreak >nul
)
goto done

:no_runtime
echo [ERROR] Portable Python runtime was not found:
echo         %GPU_PY%
goto failed

:no_bert_env
echo [ERROR] Portable BERT environment was not found:
echo         %BERT_ENV%
goto failed

:no_model
echo [ERROR] Ayaka voice checkpoint was not found.
goto failed

:no_server
echo [ERROR] TTS server script was not found:
echo         %TTS_DIR%tts_server.py
goto failed

:bad_tts_dir
echo [ERROR] Cannot open the TTS directory:
echo         %TTS_DIR%

:failed
pause

:done
endlocal
