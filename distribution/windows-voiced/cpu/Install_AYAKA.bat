@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title AYAKA Windows CPU Setup with Ayaka Voice
set "AYAKA_SETUP_ROOT=%~dp0"
set "AYAKA_TARGET=%~dp0AYAKA"
set "AYAKA_CACHE=%~dp0AYAKA-downloads"
set "CORE=AYAKA_1.2.1_Windows_x64.zip"
set "VOICE=AYAKA_1.2.1_Voice_CPU_Windows_x64.zip"
set "TAR=%SystemRoot%\System32\tar.exe"
set "PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if not exist "%TAR%" goto unsupported
if not exist "%PS%" goto unsupported
if exist "%AYAKA_TARGET%" goto existing
if not exist "%AYAKA_CACHE%" mkdir "%AYAKA_CACHE%"
if not exist "%AYAKA_CACHE%" goto failed

echo [AYAKA] Installing the game and CPU voice runtime for Windows x64.
echo [AYAKA] This setup also installs the shared Ayaka voice and Chinese BERT.
call :obtain "%CORE%" 57614552 1833b0617721aa64e813fbdc9ded143a9253313cf78078d401bf7fd77ee0286e
if errorlevel 1 goto failed
call :obtain "%VOICE%" 303191743 55a76cd712e546cbeaf74be4ae596993f67409a7ab2c07e50049b3bfa2e279ba
if errorlevel 1 goto failed
if exist "%AYAKA_TARGET%" goto existing
set "AYAKA_WORK=%~dp0.ayaka-cpu-%RANDOM%-%RANDOM%"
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
call "%~dp0Install_Voice_Assets.bat" "%AYAKA_WORK%"
if errorlevel 1 goto failed
copy /y "%~dp0README-Windows.md" "%AYAKA_WORK%\README-Windows.md" >nul
if errorlevel 1 goto failed
"%PS%" -NoLogo -NoProfile -Command "$ErrorActionPreference='Stop'; $root=[IO.Path]::GetFullPath($env:AYAKA_SETUP_ROOT).TrimEnd([char]92); $work=[IO.Path]::GetFullPath($env:AYAKA_WORK); $dest=[IO.Path]::GetFullPath($env:AYAKA_TARGET); if ([IO.Path]::GetDirectoryName($work).TrimEnd([char]92) -ne $root -or [IO.Path]::GetDirectoryName($dest).TrimEnd([char]92) -ne $root -or [IO.File]::Exists($dest) -or [IO.Directory]::Exists($dest)) { throw 'Unsafe install destination.' }; $dir=[IO.DirectoryInfo]$work; if (-not $dir.Exists -or ($dir.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Unsafe temporary install directory.' }; [IO.Directory]::Move($work,$dest)"
if errorlevel 1 goto failed
echo [AYAKA] Installed successfully. Double-click to play:
echo "%AYAKA_TARGET%\Start_AYAKA.bat"
pause
exit /b 0

:obtain
set "AYAKA_DL_NAME=%~1"
set "AYAKA_DL_LEN=%~2"
set "AYAKA_DL_SHA=%~3"
echo [AYAKA] Checking %AYAKA_DL_NAME% ...
rem This command downloads one fixed HTTPS release asset and verifies SHA-256.
"%PS%" -NoLogo -NoProfile -Command "$ErrorActionPreference='Stop'; $name=$env:AYAKA_DL_NAME; $size=[long]$env:AYAKA_DL_LEN; $expected=$env:AYAKA_DL_SHA; $out=[IO.Path]::Combine($env:AYAKA_CACHE,$name); $part=$out+'.partial'; function Valid([string]$p) { if (-not [IO.File]::Exists($p) -or ([IO.FileInfo]$p).Length -ne $size) { return $false }; $f=[IO.File]::OpenRead($p); $sha=[Security.Cryptography.SHA256]::Create(); try { return ([BitConverter]::ToString($sha.ComputeHash($f)).Replace('-','') -eq $expected) } finally { $sha.Dispose(); $f.Dispose() } }; if (Valid $out) { exit 0 }; $local=[IO.Path]::Combine($env:AYAKA_SETUP_ROOT,$name); if (Valid $local) { [IO.File]::Copy($local,$out,$true); exit 0 }; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $url='https://github.com/xcsdzhx/AYAKA/releases/download/v1.2.1/'+$name; for ($i=0; $i -lt 4; $i++) { if (Valid $part) { [IO.File]::Copy($part,$out,$true); [IO.File]::Delete($part); exit 0 }; $offset=0L; if ([IO.File]::Exists($part)) { $offset=([IO.FileInfo]$part).Length }; if ($offset -ge $size) { [IO.File]::Delete($part); $offset=0L }; Write-Host ('Downloading from byte '+$offset+' of '+$size+' ...'); try { $req=[Net.WebRequest]::Create($url); $req.Timeout=45000; $req.ReadWriteTimeout=45000; $req.UserAgent='AYAKA-Windows-Setup/1.2.1'; if ($offset -gt 0) { $req.AddRange($offset) }; $res=$req.GetResponse(); try { $mode=[IO.FileMode]::Create; if ([int]$res.StatusCode -eq 206 -and $offset -gt 0) { if ($res.Headers['Content-Range'] -notlike ('bytes '+$offset+'-*'+'/'+$size)) { throw 'Invalid resume response.' }; $mode=[IO.FileMode]::Append } elseif ([int]$res.StatusCode -ne 200) { throw 'Unexpected download response.' }; $src=$res.GetResponseStream(); $dst=[IO.File]::Open($part,$mode,[IO.FileAccess]::Write); try { $src.CopyTo($dst) } finally { $dst.Dispose(); $src.Dispose() } } finally { $res.Dispose() } } catch { Write-Warning $_.Exception.Message }; if (Valid $part) { [IO.File]::Copy($part,$out,$true); [IO.File]::Delete($part); exit 0 }; Start-Sleep -Seconds 2 }; Write-Error 'Download incomplete or SHA-256 did not match. Reopen setup to resume.'"
exit /b %ERRORLEVEL%

:unsupported
echo [ERROR] Windows 10 or 11 with its built-in PowerShell and tar is required.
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
