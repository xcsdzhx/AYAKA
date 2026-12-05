Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
$script:Product = 'AYAKA-Galgame'
$script:Limit = 128MB

function Write-AyakaLog($Callback, [string]$Text) {
    if ($Callback) { & $Callback $Text | Out-Null }
}
function Assert-AyakaRoot([string]$Root) {
    $full = [IO.Path]::GetFullPath($Root).TrimEnd('\')
    if (!(Test-Path -LiteralPath (Join-Path $full 'ayaka-galgame\index.html') -PathType Leaf) -or
        !(Test-Path -LiteralPath (Join-Path $full 'ayaka-tts\tts_server.py') -PathType Leaf)) {
        throw 'Select the AYAKA root folder, containing ayaka-galgame and ayaka-tts.'
    }
    if ((Get-Item -LiteralPath $full).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Linked project folders are not supported.' }
    return $full
}
function ConvertTo-AyakaRelative([string]$Path) {
    $p = $Path.Replace('\', '/')
    if (!$p -or $p.Length -gt 240 -or $p -match '^[\/]|[:\x00-\x1f]' -or
        @($p.Split('/') | Where-Object { !$_ -or $_ -eq '.' -or $_ -eq '..' -or $_ -match '[. ]$' -or $_ -match '^(CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])(\..*)?$' }).Count) {
        throw "Unsafe relative path: $Path"
    }
    return $p
}
function Get-AyakaSafePath([string]$Root, [string]$Relative) {
    $relativePath = ConvertTo-AyakaRelative $Relative
    $rootPath = [IO.Path]::GetFullPath($Root).TrimEnd('\')
    $full = [IO.Path]::GetFullPath((Join-Path $rootPath $relativePath.Replace('/', '\')))
    if (!$full.StartsWith($rootPath + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Path escapes the selected folder.' }
    $current = $rootPath
    foreach ($part in @('') + $relativePath.Split('/')) {
        if ($part) { $current = Join-Path $current $part }
        if (Test-Path -LiteralPath $current) {
            if ((Get-Item -LiteralPath $current -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Linked path is not allowed: $current" }
        }
    }
    return $full
}
function Test-AyakaManagedPath([string]$Path) {
    $p = ConvertTo-AyakaRelative $Path
    if ($p -in @('ayaka-galgame/index.html','ayaka-galgame/server.mjs','ayaka-tts/tts_server.py',
        'Update_AYAKA.bat','Make_Update.bat','README_Update.txt','updater/UpdateCore.psm1',
        'updater/UpdateAssistant.ps1','updater/baselines/1.0.0.json')) { return $true }
    return ($p -match '^ayaka-galgame/(js|css)/.+\.(js|mjs|css)$')
}
function Get-AyakaHash([string]$Path) { return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Write-AyakaJson([string]$Path, $Value) {
    $parent = Split-Path -Parent $Path
    [IO.Directory]::CreateDirectory($parent) | Out-Null
    [IO.File]::WriteAllText($Path, ($Value | ConvertTo-Json -Depth 20) + "`r`n", (New-Object Text.UTF8Encoding($false)))
}
function Get-AyakaManagedFiles([string]$Root) {
    $rootPath = Assert-AyakaRoot $Root
    $paths = New-Object 'System.Collections.Generic.List[string]'
    foreach ($p in @('ayaka-galgame/index.html','ayaka-galgame/server.mjs','ayaka-tts/tts_server.py',
        'Update_AYAKA.bat','Make_Update.bat','README_Update.txt','updater/UpdateCore.psm1',
        'updater/UpdateAssistant.ps1','updater/baselines/1.0.0.json')) {
        if (Test-Path -LiteralPath (Join-Path $rootPath $p) -PathType Leaf) { $paths.Add($p) }
    }
    foreach ($folder in @('ayaka-galgame/js','ayaka-galgame/css')) {
        Get-ChildItem -LiteralPath (Join-Path $rootPath $folder) -File -Recurse | ForEach-Object {
            $relative = $_.FullName.Substring($rootPath.Length + 1).Replace('\', '/')
            if (Test-AyakaManagedPath $relative) { $paths.Add($relative) }
        }
    }
    foreach ($p in ($paths | Sort-Object -Unique)) {
        $full = Get-AyakaSafePath $rootPath $p
        [pscustomobject]@{ path=$p; size=(Get-Item -LiteralPath $full).Length; sha256=(Get-AyakaHash $full) }
    }
}
function Export-AyakaBaseline {
    param([string]$SourcePath, [string]$OutputPath, [string]$Version='1.0.0')
    [void][version]$Version
    $files = @(Get-AyakaManagedFiles $SourcePath)
    Write-AyakaJson $OutputPath ([ordered]@{ schema=1; product=$script:Product; version=$Version; files=$files })
    return [pscustomobject]@{ Path=$OutputPath; Files=$files.Count }
}
function Get-AyakaInstalledVersion([string]$Root) {
    $p = Get-AyakaSafePath $Root 'ayaka-version.json'
    if (!(Test-Path -LiteralPath $p)) { return '1.0.0' }
    $data = Get-Content -LiteralPath $p -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($data.product -ne $script:Product) { throw 'Version metadata belongs to another product.' }
    [void][version]$data.version
    return [string]$data.version
}
function Assert-AyakaManifest($Manifest) {
    if ($Manifest.schema -ne 1 -or $Manifest.product -ne $script:Product) { throw 'Not an AYAKA update package.' }
    $v = [version]$Manifest.version; $base = [version]$Manifest.baseVersion
    if ($v -lt $base) { throw 'Invalid update version range.' }
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    $total = [long]0
    if (@($Manifest.files).Count -gt 1000) { throw 'Too many update files.' }
    foreach ($file in @($Manifest.files)) {
        $p = ConvertTo-AyakaRelative ([string]$file.path)
        if (!(Test-AyakaManagedPath $p)) { throw "Protected or unsupported file: $p" }
        if (!$seen.Add($p)) { throw "Duplicate update path: $p" }
        if ($file.sha256 -notmatch '^[a-fA-F0-9]{64}$' -or [long]$file.size -lt 0 -or [long]$file.size -gt 64MB) { throw "Invalid file metadata: $p" }
        $total += [long]$file.size
    }
    if ($total -gt $script:Limit) { throw 'Code update exceeds 128 MB. Large model assets must be distributed separately.' }
}
function Open-AyakaZip([string]$Path) {
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    return [IO.Compression.ZipFile]::OpenRead($Path)
}
function Assert-AyakaZip($Zip) {
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    $total = [long]0
    if ($Zip.Entries.Count -gt 1100) { throw 'Too many archive entries.' }
    foreach ($entry in $Zip.Entries) {
        $p = ConvertTo-AyakaRelative $entry.FullName
        if (!$seen.Add($p)) { throw "Duplicate archive entry: $p" }
        if ($p -notin @('manifest.json','Install_Update.bat','README_Update.txt','tools/UpdateAssistant.ps1','tools/UpdateCore.psm1') -and
            !($p.StartsWith('payload/') -and (Test-AyakaManagedPath $p.Substring(8)))) { throw "Unexpected archive entry: $p" }
        $total += [long]$entry.Length
    }
    if ($total -gt $script:Limit) { throw 'Archive expands beyond the allowed size.' }
}
function Read-AyakaZipManifest($Zip) {
    $entry = $Zip.GetEntry('manifest.json')
    if (!$entry -or $entry.Length -gt 1MB) { throw 'Missing or oversized update manifest.' }
    $reader = New-Object IO.StreamReader($entry.Open(), [Text.Encoding]::UTF8)
    try { return ($reader.ReadToEnd() | ConvertFrom-Json) } finally { $reader.Dispose() }
}
function Get-AyakaPackageInfo([string]$PackagePath) {
    $zip = $null
    try {
        if (Test-Path -LiteralPath $PackagePath -PathType Container) {
            $p = Get-AyakaSafePath $PackagePath 'manifest.json'
            if ((Get-Item -LiteralPath $p).Length -gt 1MB) { throw 'Oversized manifest.' }
            $manifest = Get-Content -LiteralPath $p -Raw -Encoding UTF8 | ConvertFrom-Json
        } else {
            $zip = Open-AyakaZip $PackagePath; Assert-AyakaZip $zip; $manifest = Read-AyakaZipManifest $zip
        }
        Assert-AyakaManifest $manifest
        return $manifest
    } finally { if ($zip) { $zip.Dispose() } }
}
function New-AyakaUpdatePackage {
    param([string]$SourcePath,[string]$BaselinePath,[string]$OutputPath,[string]$Version,[string]$Notes='',[scriptblock]$Log)
    $source = Assert-AyakaRoot $SourcePath
    if (!$BaselinePath) { $BaselinePath = Join-Path $source 'updater\baselines\1.0.0.json' }
    $baseline = Get-Content -LiteralPath $BaselinePath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($baseline.schema -ne 1 -or $baseline.product -ne $script:Product) { throw 'Invalid baseline manifest.' }
    if ([version]$Version -lt [version]$baseline.version) { throw 'New version must not be older than the baseline.' }
    $old = @{}; foreach ($file in $baseline.files) { $old[$file.path] = $file.sha256 }
    $files = @(Get-AyakaManagedFiles $source | Where-Object { !$old.ContainsKey($_.path) -or $old[$_.path] -ne $_.sha256 })
    $manifest = [ordered]@{ schema=1; product=$script:Product; version=$Version; baseVersion=$baseline.version;
        createdUtc=[DateTime]::UtcNow.ToString('o'); notes=$Notes; files=$files }
    Assert-AyakaManifest ([pscustomobject]$manifest)
    if (!$files.Count) { throw 'There are no changed code files to package.' }
    if (Test-Path -LiteralPath $OutputPath) { throw 'Output file already exists. Choose another filename.' }
    foreach ($tool in @('UpdateAssistant.ps1','UpdateCore.psm1')) {
        if (!(Test-Path -LiteralPath (Join-Path $source ('updater\'+$tool)))) { throw 'Update tools are missing from the source folder.' }
    }
    $out = [IO.Path]::GetFullPath($OutputPath)
    [IO.Directory]::CreateDirectory((Split-Path -Parent $out)) | Out-Null
    $work = Get-AyakaSafePath $source ('.update-work/' + [Guid]::NewGuid().ToString('N'))
    [IO.Directory]::CreateDirectory($work) | Out-Null
    $archive = $null; $ownedOutput=$false
    try {
        Write-AyakaJson (Join-Path $work 'manifest.json') $manifest
        $launcher = @('@echo off','setlocal EnableExtensions DisableDelayedExpansion',
            'start "" powershell.exe -NoLogo -NoProfile -WindowStyle Hidden -STA -ExecutionPolicy Bypass -File "%~dp0tools\UpdateAssistant.ps1" -PackagePath "%~dp0." -View Install','endlocal') -join "`r`n"
        [IO.File]::WriteAllText((Join-Path $work 'Install_Update.bat'),$launcher+"`r`n",[Text.Encoding]::ASCII)
        Add-Type -AssemblyName System.IO.Compression
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $archive = [IO.Compression.ZipFile]::Open($out,[IO.Compression.ZipArchiveMode]::Create)
        $ownedOutput=$true
        foreach ($name in @('manifest.json','Install_Update.bat')) { [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive,(Join-Path $work $name),$name) | Out-Null }
        foreach ($name in @('UpdateAssistant.ps1','UpdateCore.psm1')) { [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive,(Join-Path $source ('updater\'+$name)),('tools/'+$name)) | Out-Null }
        if (Test-Path -LiteralPath (Join-Path $source 'README_Update.txt')) { [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive,(Join-Path $source 'README_Update.txt'),'README_Update.txt') | Out-Null }
        foreach ($file in $files) {
            Write-AyakaLog $Log ("Packing " + $file.path)
            $full = Get-AyakaSafePath $source $file.path
            [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive,$full,('payload/'+$file.path),[IO.Compression.CompressionLevel]::Optimal) | Out-Null
        }
        $archive.Dispose(); $archive = $null
        return [pscustomobject]@{ Path=$out; Version=$Version; Files=$files.Count; Bytes=(Get-Item -LiteralPath $out).Length }
    } catch {
        if ($archive) { $archive.Dispose(); $archive=$null }
        if ($ownedOutput -and (Test-Path -LiteralPath $out -PathType Leaf)) { Remove-Item -LiteralPath $out -Force }
        throw
    } finally {
        if ($archive) { $archive.Dispose() }
        if ($work.StartsWith($source+'\.update-work\',[StringComparison]::OrdinalIgnoreCase)) { Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue }
    }
}
function Get-AyakaRunningProcesses([string]$Root) {
    $game = (Join-Path $Root 'ayaka-galgame')+'\'; $tts = (Join-Path $Root 'ayaka-tts')+'\'
    return @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -in @('node.exe','python.exe','pythonw.exe') -and $_.CommandLine -and
        ($_.CommandLine.IndexOf($game,[StringComparison]::OrdinalIgnoreCase) -ge 0 -or $_.CommandLine.IndexOf($tts,[StringComparison]::OrdinalIgnoreCase) -ge 0)
    })
}
function Stop-AyakaForUpdate([string]$Root,[switch]$StopRunning) {
    $processes = @(Get-AyakaRunningProcesses $Root)
    if ($processes.Count -and !$StopRunning) { throw 'AYAKA is running. Close this installation first, or enable the stop-services option.' }
    foreach ($process in $processes) { Stop-Process -Id $process.ProcessId -Force }
}
function Set-AyakaFileAtomic([string]$Source,[string]$Destination) {
    [IO.Directory]::CreateDirectory((Split-Path -Parent $Destination)) | Out-Null
    $temp = $Destination + '.ayaka-' + [Guid]::NewGuid().ToString('N')
    $replaced = $temp + '.old'
    try {
        [IO.File]::Copy($Source,$temp,$false)
        if ([IO.File]::Exists($Destination)) { [IO.File]::Replace($temp,$Destination,$replaced) }
        else { [IO.File]::Move($temp,$Destination) }
    } finally {
        if ([IO.File]::Exists($temp)) { [IO.File]::Delete($temp) }
        if ([IO.File]::Exists($replaced)) { [IO.File]::Delete($replaced) }
    }
}
function Restore-AyakaJournal([string]$Root,[string]$BackupPath,$Journal,[scriptblock]$Log) {
    foreach ($record in @($Journal.records)) {
        if ($record.path -ne 'ayaka-version.json' -and !(Test-AyakaManagedPath $record.path)) { throw 'Backup contains a protected path.' }
        $dest = Get-AyakaSafePath $Root $record.path
        if ($record.existed) {
            $saved = Get-AyakaSafePath $BackupPath ('files/'+$record.path)
            if ((Get-AyakaHash $saved) -ne $record.sha256) { throw 'Backup integrity check failed.' }
        }
    }
    foreach ($record in @($Journal.records)) {
        $dest = Get-AyakaSafePath $Root $record.path
        Write-AyakaLog $Log ("Restoring " + $record.path)
        if ($record.existed) { Set-AyakaFileAtomic (Get-AyakaSafePath $BackupPath ('files/'+$record.path)) $dest }
        elseif (Test-Path -LiteralPath $dest -PathType Leaf) { Remove-Item -LiteralPath $dest -Force }
    }
}
function Install-AyakaUpdate {
    param([string]$TargetPath,[string]$PackagePath,[switch]$StopRunning,[scriptblock]$Log)
    $root = Assert-AyakaRoot $TargetPath
    $manifest = Get-AyakaPackageInfo $PackagePath
    $current = Get-AyakaInstalledVersion $root
    if ([version]$current -lt [version]$manifest.baseVersion -or [version]$current -gt [version]$manifest.version) { throw 'This update cannot be applied to the current version.' }
    $lockPath = Get-AyakaSafePath $root '.update-lock'
    $lock = $null; $zip=$null; $work=$null; $backup=$null; $journal=$null
    try {
        $lock = [IO.File]::Open($lockPath,[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
        $work = Get-AyakaSafePath $root ('.update-work/'+[Guid]::NewGuid().ToString('N'))
        [IO.Directory]::CreateDirectory($work) | Out-Null
        $loose = Test-Path -LiteralPath $PackagePath -PathType Container
        if (!$loose) { $zip = Open-AyakaZip $PackagePath; Assert-AyakaZip $zip }
        $changed = New-Object 'System.Collections.Generic.List[object]'
        foreach ($file in $manifest.files) {
            $dest = Get-AyakaSafePath $root $file.path
            $staged = Get-AyakaSafePath $work $file.path
            [IO.Directory]::CreateDirectory((Split-Path -Parent $staged)) | Out-Null
            if ($loose) { $source = Get-AyakaSafePath $PackagePath ('payload/'+$file.path); [IO.File]::Copy($source,$staged,$false) }
            else {
                $entry = $zip.GetEntry('payload/'+$file.path)
                if (!$entry -or $entry.Length -ne [long]$file.size) { throw "Missing or invalid payload: $($file.path)" }
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,$staged,$false)
            }
            if ((Get-Item -LiteralPath $staged).Length -ne [long]$file.size -or (Get-AyakaHash $staged) -ne $file.sha256) { throw "SHA256 check failed: $($file.path)" }
            if (!(Test-Path -LiteralPath $dest -PathType Leaf) -or (Get-AyakaHash $dest) -ne $file.sha256) { $changed.Add($file) }
            Write-AyakaLog $Log ("Verified " + $file.path)
        }
        if ($zip) { $zip.Dispose(); $zip=$null }
        if (!$changed.Count -and $current -eq $manifest.version) { return [pscustomobject]@{ Version=$current; Files=0; Backup=''; AlreadyCurrent=$true } }
        Stop-AyakaForUpdate $root -StopRunning:$StopRunning
        $backup = Get-AyakaSafePath $root ('.update-backups/'+[DateTime]::Now.ToString('yyyyMMdd-HHmmss')+'-'+[Guid]::NewGuid().ToString('N').Substring(0,8))
        [IO.Directory]::CreateDirectory($backup) | Out-Null
        $records = New-Object 'System.Collections.Generic.List[object]'
        $journal = [ordered]@{ schema=1; product=$script:Product; fromVersion=$current; toVersion=$manifest.version;
            status='preparing'; createdUtc=[DateTime]::UtcNow.ToString('o'); records=@() }
        $paths = @($changed | ForEach-Object { $_.path }) + @('ayaka-version.json')
        foreach ($p in $paths) {
            $dest = Get-AyakaSafePath $root $p; $exists = Test-Path -LiteralPath $dest -PathType Leaf
            $hash = ''
            if ($exists) {
                $saved = Get-AyakaSafePath $backup ('files/'+$p)
                [IO.Directory]::CreateDirectory((Split-Path -Parent $saved)) | Out-Null
                [IO.File]::Copy($dest,$saved,$false); $hash=Get-AyakaHash $saved
            }
            $records.Add([pscustomobject]@{ path=$p; existed=$exists; sha256=$hash })
        }
        $journal.records=@($records.ToArray()); $journal.status='applying'; Write-AyakaJson (Join-Path $backup 'journal.json') $journal
        foreach ($file in $changed) {
            Write-AyakaLog $Log ("Updating " + $file.path)
            Set-AyakaFileAtomic (Get-AyakaSafePath $work $file.path) (Get-AyakaSafePath $root $file.path)
        }
        Write-AyakaJson (Join-Path $work 'version.json') ([ordered]@{ product=$script:Product; version=$manifest.version; updatedUtc=[DateTime]::UtcNow.ToString('o') })
        Set-AyakaFileAtomic (Join-Path $work 'version.json') (Get-AyakaSafePath $root 'ayaka-version.json')
        $journal.status='complete'; Write-AyakaJson (Join-Path $backup 'journal.json') $journal
        return [pscustomobject]@{ Version=$manifest.version; Files=$changed.Count; Backup=$backup; AlreadyCurrent=$false }
    } catch {
        $original = $_
        if ($journal -and $journal.status -in @('applying','complete')) {
            try { Restore-AyakaJournal $root $backup ([pscustomobject]$journal) $Log; $journal.status='rolled-back'; Write-AyakaJson (Join-Path $backup 'journal.json') $journal }
            catch { throw ("Update failed and automatic rollback was incomplete. Backup: $backup. Original: $original. Rollback: $_") }
        }
        throw $original
    } finally {
        if ($zip) { $zip.Dispose() }
        if ($work -and $work.StartsWith($root+'\.update-work\',[StringComparison]::OrdinalIgnoreCase)) { Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue }
        if ($lock) { $lock.Dispose(); if (Test-Path -LiteralPath $lockPath -PathType Leaf) { Remove-Item -LiteralPath $lockPath -Force } }
    }
}
function Get-AyakaLastBackup([string]$TargetPath) {
    $root = Assert-AyakaRoot $TargetPath
    $folder = Get-AyakaSafePath $root '.update-backups'
    if (!(Test-Path -LiteralPath $folder)) { return $null }
    foreach ($dir in (Get-ChildItem -LiteralPath $folder -Directory | Sort-Object CreationTimeUtc -Descending)) {
        $p = Get-AyakaSafePath $root ('.update-backups/'+$dir.Name+'/journal.json')
        if (!(Test-Path -LiteralPath $p -PathType Leaf)) { continue }
        $j = Get-Content -LiteralPath $p -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($j.product -eq $script:Product -and $j.status -in @('complete','applying')) { return [pscustomobject]@{Path=$dir.FullName;Journal=$j} }
    }
    return $null
}
function Restore-AyakaUpdate {
    param([string]$TargetPath,[switch]$StopRunning,[scriptblock]$Log)
    $root = Assert-AyakaRoot $TargetPath
    $backup = Get-AyakaLastBackup $root
    if (!$backup) { throw 'No restorable update backup was found.' }
    $lockPath = Get-AyakaSafePath $root '.update-lock'; $lock=$null
    try {
        $lock=[IO.File]::Open($lockPath,[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
        Stop-AyakaForUpdate $root -StopRunning:$StopRunning
        Restore-AyakaJournal $root $backup.Path $backup.Journal $Log
        $backup.Journal.status='rolled-back'; Write-AyakaJson (Join-Path $backup.Path 'journal.json') $backup.Journal
        return [pscustomobject]@{ Version=(Get-AyakaInstalledVersion $root); Backup=$backup.Path }
    } finally { if ($lock) { $lock.Dispose(); if (Test-Path -LiteralPath $lockPath -PathType Leaf) { Remove-Item -LiteralPath $lockPath -Force } } }
}
Export-ModuleMember -Function Export-AyakaBaseline,Get-AyakaInstalledVersion,Get-AyakaPackageInfo,New-AyakaUpdatePackage,Install-AyakaUpdate,Get-AyakaLastBackup,Restore-AyakaUpdate
