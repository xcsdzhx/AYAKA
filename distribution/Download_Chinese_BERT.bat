@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "BERT_DIR=%~dp0Genshin_bert\bert\chinese-roberta-wwm-ext-large"
set "BERT_FILE=%BERT_DIR%\pytorch_model.bin"
set "BERT_TEMP=%BERT_FILE%.download"
set "BERT_SHA=4ac62d49144d770c5ca9a5d1d3039c4995665a080febe63198189857c6bd11cd"
set "BERT_URL=https://huggingface.co/hfl/chinese-roberta-wwm-ext-large/resolve/a25cc9e05974bd9687e528edd516f2cfdb3f5db9/pytorch_model.bin"
if not exist "%BERT_DIR%\tokenizer.json" goto wrong_folder
if not exist "%BERT_FILE%" goto download
powershell.exe -NoLogo -NoProfile -Command "if ((Get-FileHash -LiteralPath $env:BERT_FILE -Algorithm SHA256).Hash -ne $env:BERT_SHA) { exit 1 }"
if errorlevel 1 goto existing_file
goto ready

:download
echo [AYAKA] Downloading the Chinese text encoder from HFL (about 1.31 GB).
curl.exe --fail --location --retry 2 --progress-bar --output "%BERT_TEMP%" "%BERT_URL%"
if errorlevel 1 goto failed
powershell.exe -NoLogo -NoProfile -Command "$ErrorActionPreference='Stop'; if ((Get-FileHash -LiteralPath $env:BERT_TEMP -Algorithm SHA256).Hash -ne $env:BERT_SHA) { throw 'SHA-256 mismatch' }; Move-Item -LiteralPath $env:BERT_TEMP -Destination $env:BERT_FILE -ErrorAction Stop"
if errorlevel 1 goto failed

:ready
echo [AYAKA] Chinese BERT is ready. The character voice checkpoint is a separate file.
pause
exit /b 0

:wrong_folder
echo [ERROR] Extract this script with the voice pack. The tokenizer directory was not found.
goto failed

:existing_file
echo [ERROR] The existing pytorch_model.bin did not match the expected SHA-256. No file was overwritten.

:failed
echo [ERROR] Chinese BERT setup did not complete.
pause
exit /b 1
