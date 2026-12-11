@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title AYAKA Windows NVIDIA CUDA Setup with Ayaka Voice
set "AYAKA_SETUP_ROOT=%~dp0"
set "AYAKA_TARGET=%~dp0AYAKA"
set "AYAKA_CACHE=%~dp0AYAKA-downloads"
set "CORE=AYAKA_1.2.1_Windows_x64.zip"
set "VOICE=AYAKA_1.2.1_Voice_CPU_Windows_x64.zip"
set "TORCH=torch-2.11.0+cu130-cp311-cp311-win_amd64.whl"
set "AUDIO=torchaudio-2.11.0+cu130-cp311-cp311-win_amd64.whl"
set "TAR=%SystemRoot%\System32\tar.exe"
set "PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if not exist "%TAR%" goto unsupported
if not exist "%PS%" goto unsupported
if exist "%AYAKA_TARGET%" goto existing
set "AYAKA_NVIDIA_SMI=%SystemRoot%\System32\nvidia-smi.exe"
if not exist "%AYAKA_NVIDIA_SMI%" set "AYAKA_NVIDIA_SMI=%ProgramW6432%\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
if not exist "%AYAKA_NVIDIA_SMI%" goto no_nvidia
"%PS%" -NoLogo -NoProfile -Command "$v=@(& $env:AYAKA_NVIDIA_SMI '--query-gpu=driver_version' '--format=csv,noheader' 2>$null); if ($LASTEXITCODE -ne 0 -or $v.Count -eq 0 -or ([string]$v[0]).Trim() -notmatch '^([0-9]+)\.[0-9]+') { exit 1 }; if ([int]$Matches[1] -lt 580) { exit 2 }; exit 0"
if errorlevel 2 goto old_driver
if errorlevel 1 goto no_nvidia
if not exist "%AYAKA_CACHE%" mkdir "%AYAKA_CACHE%"
if not exist "%AYAKA_CACHE%" goto failed

echo [AYAKA] Installing the game and NVIDIA CUDA 13.0 voice runtime for Windows x64.
echo [AYAKA] Downloads total about 4.36 GB, including Ayaka voice and Chinese BERT.
call :obtain "%CORE%" 57614552 1833b0617721aa64e813fbdc9ded143a9253313cf78078d401bf7fd77ee0286e
if errorlevel 1 goto failed
call :obtain "%VOICE%" 303191743 55a76cd712e546cbeaf74be4ae596993f67409a7ab2c07e50049b3bfa2e279ba
if errorlevel 1 goto failed
call :obtain "%TORCH%" 1915194626 a1ff66c0ad21bf48c3187e84a08a6895d48e9bae435e27811b0b65f36bef4555 pytorch
if errorlevel 1 goto failed
call :obtain "%AUDIO%" 1722737 04aadf807c27df785c6e3463e70bb1a657ed2d1a16b5578114c9fdf7e8c1ac10 pytorch
if errorlevel 1 goto failed
if exist "%AYAKA_TARGET%" goto existing
set "AYAKA_WORK=%~dp0.ayaka-nv-%RANDOM%-%RANDOM%"
if exist "%AYAKA_WORK%" goto failed
mkdir "%AYAKA_WORK%"
if errorlevel 1 goto failed
"%TAR%" -xf "%AYAKA_CACHE%\%CORE%" --strip-components 1 -C "%AYAKA_WORK%"
if errorlevel 1 goto failed
"%TAR%" -xf "%AYAKA_CACHE%\%VOICE%" --strip-components 1 -C "%AYAKA_WORK%"
if errorlevel 1 goto failed
if not exist "%AYAKA_WORK%\Start_AYAKA.bat" goto failed
if not exist "%AYAKA_WORK%\runtime\node\node.exe" goto failed
if not exist "%AYAKA_WORK%\ayaka-tts\gpu-runtime\python.exe" goto failed
if not exist "%AYAKA_WORK%\Genshin_bert\bertvenv\Lib\site-packages\torch\__init__.py" goto failed

set "PYTHONHOME=%AYAKA_WORK%\Genshin_bert\bertvenv"
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PIP_CONFIG_FILE=NUL"
set "TEMP=%AYAKA_CACHE%\pip-tmp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
if not exist "%TEMP%" goto failed
echo [AYAKA] Installing the verified NVIDIA packages in the bundled Python only.
"%PYTHONHOME%\python.exe" -I -B -m pip --isolated --disable-pip-version-check --no-input install --no-index --no-deps --no-compile --no-cache-dir --force-reinstall "%AYAKA_CACHE%\%TORCH%" "%AYAKA_CACHE%\%AUDIO%"
if errorlevel 1 goto failed
"%PYTHONHOME%\python.exe" -I -B -m pip --isolated --disable-pip-version-check check
if errorlevel 1 goto failed
echo [AYAKA] Checking an actual CUDA calculation before publishing the install folder.
"%AYAKA_WORK%\ayaka-tts\gpu-runtime\python.exe" -B -s -c "import torch, torchaudio; assert torch.__version__=='2.11.0+cu130' and torchaudio.__version__=='2.11.0+cu130'; assert torch.version.cuda=='13.0' and torch.cuda.is_available(); assert torch.tensor([1.,2.,3.],device='cuda').square().sum().item()==14.; print('CUDA works:',torch.cuda.get_device_name(0))"
if errorlevel 1 goto cuda_failed
call "%~dp0Install_Voice_Assets.bat" "%AYAKA_WORK%"
if errorlevel 1 goto failed
copy /y "%~dp0README-Windows.md" "%AYAKA_WORK%\README-Windows.md" >nul
if errorlevel 1 goto failed
"%PS%" -NoLogo -NoProfile -Command "$ErrorActionPreference='Stop'; $root=[IO.Path]::GetFullPath($env:AYAKA_SETUP_ROOT).TrimEnd([char]92); $work=[IO.Path]::GetFullPath($env:AYAKA_WORK); $dest=[IO.Path]::GetFullPath($env:AYAKA_TARGET); if ([IO.Path]::GetDirectoryName($work) -ne $root -or [IO.Path]::GetDirectoryName($dest) -ne $root -or [IO.File]::Exists($dest) -or [IO.Directory]::Exists($dest)) { throw 'Unsafe install destination.' }; $dir=[IO.DirectoryInfo]$work; if (-not $dir.Exists -or ($dir.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Unsafe temporary install directory.' }; [IO.Directory]::Move($work,$dest)"
if errorlevel 1 goto failed
echo [AYAKA] Installed successfully. Double-click to play:
echo "%AYAKA_TARGET%\Start_AYAKA.bat"
pause
exit /b 0

:obtain
set "AYAKA_DL_NAME=%~1"
set "AYAKA_DL_LEN=%~2"
set "AYAKA_DL_SHA=%~3"
set "AYAKA_DL_SOURCE=%~4"
echo [AYAKA] Checking %AYAKA_DL_NAME% ...
rem Download only the named GitHub release asset or the pinned official PyTorch wheel.
"%PS%" -NoLogo -NoProfile -Command "$ErrorActionPreference='Stop'; $name=$env:AYAKA_DL_NAME; $size=[long]$env:AYAKA_DL_LEN; $expected=$env:AYAKA_DL_SHA; $out=[IO.Path]::Combine($env:AYAKA_CACHE,$name); $part=$out+'.partial'; function Valid([string]$p) { if (-not [IO.File]::Exists($p) -or ([IO.FileInfo]$p).Length -ne $size) { return $false }; $f=[IO.File]::OpenRead($p); $sha=[Security.Cryptography.SHA256]::Create(); try { return ([BitConverter]::ToString($sha.ComputeHash($f)).Replace('-','') -eq $expected) } finally { $sha.Dispose(); $f.Dispose() } }; function Save-VerifiedPart { if ([IO.File]::Exists($out)) { [IO.File]::Delete($out) }; [IO.File]::Move($part,$out) }; if (Valid $out) { exit 0 }; $local=[IO.Path]::Combine($env:AYAKA_SETUP_ROOT,$name); if (Valid $local) { [IO.File]::Copy($local,$out,$true); exit 0 }; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $base='https://github.com/xcsdzhx/AYAKA/releases/download/v1.2.1/'; if ($env:AYAKA_DL_SOURCE -eq 'pytorch') { $base='https://download-r2.pytorch.org/whl/cu130/' }; $url=$base+[uri]::EscapeDataString($name); for ($i=0; $i -lt 4; $i++) { if (Valid $part) { Save-VerifiedPart; exit 0 }; $offset=0L; if ([IO.File]::Exists($part)) { $offset=([IO.FileInfo]$part).Length }; if ($offset -ge $size) { [IO.File]::Delete($part); $offset=0L }; [Console]::WriteLine(('Downloading from byte '+$offset+' of '+$size+' ...')); try { $req=[Net.WebRequest]::Create($url); $req.Timeout=45000; $req.ReadWriteTimeout=45000; $req.UserAgent='AYAKA-NVIDIA-Setup/1.2.1'; if ($offset -gt 0) { $req.AddRange($offset) }; $res=$req.GetResponse(); try { $mode=[IO.FileMode]::Create; if ([int]$res.StatusCode -eq 206 -and $offset -gt 0) { if ($res.Headers['Content-Range'] -notlike ('bytes '+$offset+'-*'+'/'+$size)) { throw 'Invalid resume response.' }; $mode=[IO.FileMode]::Append } elseif ([int]$res.StatusCode -ne 200) { throw 'Unexpected download response.' }; $src=$res.GetResponseStream(); $dst=[IO.File]::Open($part,$mode,[IO.FileAccess]::Write); try { $buf=New-Object byte[] 1048576; $clock=[Diagnostics.Stopwatch]::StartNew(); $next=15; while (($n=$src.Read($buf,0,$buf.Length)) -gt 0) { $dst.Write($buf,0,$n); if ($clock.Elapsed.TotalSeconds -ge $next) { [Console]::WriteLine(('Downloaded {0:N1} of {1:N1} MiB' -f ($dst.Length/1MB),($size/1MB))); $next+=15 } } } finally { $dst.Dispose(); $src.Dispose() } } finally { $res.Dispose() } } catch { [Console]::WriteLine($_.Exception.Message) }; if (Valid $part) { Save-VerifiedPart; exit 0 }; [Threading.Thread]::Sleep(2000) }; throw 'Download incomplete or SHA-256 did not match. Reopen setup to resume.'"
exit /b %ERRORLEVEL%

:unsupported
echo [ERROR] Windows 10 or 11 with its built-in PowerShell and tar is required.
goto failed

:no_nvidia
echo [ERROR] No usable NVIDIA CUDA GPU was found. AMD GPUs cannot use this CUDA edition.
echo Please install the NVIDIA driver if you have an NVIDIA GPU, or choose the CPU edition.
goto failed

:old_driver
echo [ERROR] CUDA 13.0 requires an NVIDIA driver in the R580 series or newer.
echo Update the NVIDIA driver, or choose the CPU edition.
goto failed

:cuda_failed
echo [ERROR] The GPU did not pass the CUDA test. Choose the CPU edition if this GPU or driver is unsupported.
goto failed

:existing
echo [ERROR] An AYAKA folder already exists here. No existing installation was overwritten.
echo Extract the setup to a new empty folder and run it there.
pause
exit /b 1

:failed
echo [ERROR] Setup did not complete. Completed and partial downloads are kept here:
echo "%AYAKA_CACHE%"
if defined AYAKA_WORK echo Partial install, if created: "%AYAKA_WORK%"
pause
exit /b 1
