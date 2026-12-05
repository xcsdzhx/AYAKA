param(
    [string]$TargetPath='', [string]$PackagePath='', [string]$SourcePath='',
    [string]$BaselinePath='', [string]$OutputPath='', [string]$Version='', [string]$Notes='',
    [ValidateSet('Install','Build')][string]$View='Install',
    [switch]$Install, [switch]$Build, [switch]$Restore, [switch]$StopRunning,
    [string]$CapturePath=''
)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'UpdateCore.psm1') -Force
$homeRoot = Split-Path -Parent $PSScriptRoot
if (!$TargetPath -and (Test-Path -LiteralPath (Join-Path $homeRoot 'ayaka-galgame\index.html'))) { $TargetPath=$homeRoot }
if (!$SourcePath) { $SourcePath=$TargetPath }
if ($Install -or $Build -or $Restore) {
    try {
        $log = { param($line) Write-Host $line }
        if ($Install) { $result=Install-AyakaUpdate -TargetPath $TargetPath -PackagePath $PackagePath -StopRunning:$StopRunning -Log $log }
        elseif ($Build) { $result=New-AyakaUpdatePackage -SourcePath $SourcePath -BaselinePath $BaselinePath -OutputPath $OutputPath -Version $Version -Notes $Notes -Log $log }
        else { $result=Restore-AyakaUpdate -TargetPath $TargetPath -StopRunning:$StopRunning -Log $log }
        $result | ConvertTo-Json -Depth 6; exit 0
    } catch { Write-Error $_; exit 1 }
}

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[Windows.Forms.Application]::EnableVisualStyles()
$script:busy=$false
$background=[Drawing.Color]::FromArgb(15,28,44)
$panelColor=[Drawing.Color]::FromArgb(23,42,61)
$fieldColor=[Drawing.Color]::FromArgb(11,25,40)
$textColor=[Drawing.Color]::FromArgb(220,234,243)
$mutedColor=[Drawing.Color]::FromArgb(150,177,197)
$goldColor=[Drawing.Color]::FromArgb(215,195,151)
$accentColor=[Drawing.Color]::FromArgb(184,216,229)
$font=New-Object Drawing.Font('Microsoft YaHei UI',9)
if ($CapturePath) {
    Add-Type -TypeDefinition 'public class AyakaCaptureForm : System.Windows.Forms.Form { protected override bool ShowWithoutActivation { get { return true; } } }' -ReferencedAssemblies System.Windows.Forms,System.Drawing
    $form=New-Object AyakaCaptureForm
} else { $form=New-Object Windows.Forms.Form }
$form.Text='AYAKA 更新助手'; $form.ClientSize=New-Object Drawing.Size(920,730)
$form.MinimumSize=New-Object Drawing.Size(840,700); $form.StartPosition='CenterScreen'
$form.BackColor=$background; $form.ForeColor=$textColor; $form.Font=$font
$form.AutoScaleMode='Dpi'
function Add-Label($Parent,$Text,$X,$Y,$W,$H=24) {
    $c=New-Object Windows.Forms.Label; $c.Text=$Text; $c.Location=New-Object Drawing.Point($X,$Y)
    $c.Size=New-Object Drawing.Size($W,$H); $c.ForeColor=$mutedColor; $Parent.Controls.Add($c); return $c
}
function Add-Field($Parent,$X,$Y,$W,$Value='') {
    $c=New-Object Windows.Forms.TextBox; $c.Location=New-Object Drawing.Point($X,$Y)
    $c.Size=New-Object Drawing.Size($W,28); $c.Text=$Value; $c.BackColor=$fieldColor
    $c.ForeColor=$textColor; $c.BorderStyle='FixedSingle'; $c.Anchor='Top,Left,Right'
    $Parent.Controls.Add($c); return $c
}
function Add-Button($Parent,$Text,$X,$Y,$W,$Primary=$false) {
    $c=New-Object Windows.Forms.Button; $c.Text=$Text; $c.Location=New-Object Drawing.Point($X,$Y)
    $c.Size=New-Object Drawing.Size($W,38); $c.FlatStyle='Flat'; $c.FlatAppearance.BorderSize=1
    $c.FlatAppearance.BorderColor=[Drawing.Color]::FromArgb(75,109,131)
    $c.BackColor=$panelColor; $c.ForeColor=$textColor; $c.Cursor='Hand'
    if ($Primary) { $c.BackColor=$accentColor; $c.ForeColor=$background; $c.FlatAppearance.BorderColor=$accentColor }
    $Parent.Controls.Add($c); return $c
}
function Select-Folder($Field) {
    $dialog=New-Object Windows.Forms.FolderBrowserDialog; $dialog.Description='选择 AYAKA 根目录（包含 ayaka-galgame 和 ayaka-tts）'
    if (Test-Path -LiteralPath $Field.Text -PathType Container) { $dialog.SelectedPath=$Field.Text }
    if ($dialog.ShowDialog($form) -eq 'OK') { $Field.Text=$dialog.SelectedPath }
    $dialog.Dispose()
}
function Show-AyakaError($ErrorObject) {
    $status.Text='未完成，请检查下方信息。'; $status.ForeColor=[Drawing.Color]::FromArgb(230,163,164)
    $message=[string]$ErrorObject
    if ($message -like '*Select the AYAKA root*') { $message='请选择原来游戏的 AYAKA 根目录，而不是 ayaka-galgame 子目录。' }
    elseif ($message -like '*AYAKA is running*') { $message='此目录的游戏或语音服务仍在运行。请先关闭，或勾选“安装时关闭此目录的游戏与语音服务”。' }
    elseif ($message -like '*current version*') { $message='更新包版本不适用于当前安装，不能降级或跳过要求的基线版本。' }
    elseif ($message -like '*Output file already exists*') { $message='该更新包文件已经存在，请换一个版本号或输出文件名。' }
    $logBox.AppendText("错误：$message`r`n")
    [Windows.Forms.MessageBox]::Show($form,$message,'AYAKA 更新助手','OK','Error') | Out-Null
}
$brand=Add-Label $form 'AYAKA 更新助手' 30 22 650 40
$brand.ForeColor=$textColor; $brand.Font=New-Object Drawing.Font('Microsoft YaHei UI',22,[Drawing.FontStyle]::Bold)
$subtitle=Add-Label $form '只传变化，不重新下载。保留你的设置，也留好回退的余地。' 32 72 820 26
$tabs=New-Object Windows.Forms.Panel; $tabs.Location=New-Object Drawing.Point(28,112)
$tabs.Size=New-Object Drawing.Size(864,425); $tabs.Anchor='Top,Left,Right'; $tabs.BackColor=$background
$form.Controls.Add($tabs)
$installPage=New-Object Windows.Forms.Panel; $buildPage=New-Object Windows.Forms.Panel
foreach ($page in @($installPage,$buildPage)) {
    $page.Location=New-Object Drawing.Point(0,46); $page.Size=New-Object Drawing.Size(864,379)
    $page.Anchor='Top,Left,Right'; $page.BackColor=$panelColor; $tabs.Controls.Add($page)
}
$installTab=Add-Button $tabs '安装更新' 0 0 154
$buildTab=Add-Button $tabs '制作更新包' 162 0 154
function Set-AyakaView([string]$Name) {
    $isInstall=$Name -eq 'Install'; $installPage.Visible=$isInstall; $buildPage.Visible=!$isInstall
    $installTab.BackColor=if ($isInstall) { $accentColor } else { $panelColor }
    $installTab.ForeColor=if ($isInstall) { $background } else { $mutedColor }
    $buildTab.BackColor=if (!$isInstall) { $accentColor } else { $panelColor }
    $buildTab.ForeColor=if (!$isInstall) { $background } else { $mutedColor }
}
$installTab.add_Click({ Set-AyakaView 'Install' }); $buildTab.add_Click({ Set-AyakaView 'Build' })
[void](Add-Label $installPage '01  游戏安装目录' 22 23 680)
$targetField=Add-Field $installPage 22 53 684 $TargetPath
$targetBrowse=Add-Button $installPage '选择目录' 722 48 106; $targetBrowse.Anchor='Top,Right'
$targetBrowse.add_Click({ Select-Folder $targetField; Update-PackageSummary })
[void](Add-Label $installPage '02  更新包（ZIP，或首次解压后的更新目录）' 22 98 750)
$packageField=Add-Field $installPage 22 128 684 $PackagePath
$packageBrowse=Add-Button $installPage '选择更新包' 722 123 106; $packageBrowse.Anchor='Top,Right'
$packageBrowse.add_Click({
    $dialog=New-Object Windows.Forms.OpenFileDialog; $dialog.Filter='AYAKA 更新包 (*.zip)|*.zip'; $dialog.Title='选择收到的 AYAKA 更新包'
    if ($dialog.ShowDialog($form) -eq 'OK') { $packageField.Text=$dialog.FileName; Update-PackageSummary }; $dialog.Dispose()
})
$summary=Add-Label $installPage '选择更新包后，这里会显示版本与更新文件数量。' 24 174 800 56
$summary.ForeColor=$goldColor; $summary.Anchor='Top,Left,Right'
$stopCheck=New-Object Windows.Forms.CheckBox; $stopCheck.Text='安装时关闭此目录的游戏与语音服务（不会关闭 Ollama）'
$stopCheck.Location=New-Object Drawing.Point(22,236); $stopCheck.Size=New-Object Drawing.Size(800,26); $stopCheck.Checked=$true
$stopCheck.ForeColor=$textColor; $installPage.Controls.Add($stopCheck)
[void](Add-Label $installPage '更新前校验 SHA256 并自动备份。AI 配置、密钥、存档及大型模型保持不变。' 24 276 800 28)
$installButton=Add-Button $installPage '安装更新' 22 322 156 $true
$restoreButton=Add-Button $installPage '恢复上次更新' 192 322 156
$infoButton=Add-Button $installPage '查看更新内容' 362 322 140
$infoButton.add_Click({
    try {
        $m=Get-AyakaPackageInfo $packageField.Text
        $detail="版本 $($m.version) · 基线 $($m.baseVersion)`r`n$($m.notes)`r`n`r`n"+(@($m.files | ForEach-Object { $_.path }) -join "`r`n")+"`r`n`r`nAI 配置、密钥、启动脚本和模型资源不会被替换。"
        [Windows.Forms.MessageBox]::Show($form,$detail,'更新内容','OK','Information') | Out-Null
    } catch { Show-AyakaError $_ }
})

[void](Add-Label $buildPage '源目录（建议选分享版；只扫描允许更新的代码文件）' 22 18 790)
$sourceField=Add-Field $buildPage 22 46 684 $SourcePath
$sourceBrowse=Add-Button $buildPage '选择目录' 722 41 106; $sourceBrowse.Anchor='Top,Right'
$sourceBrowse.add_Click({ Select-Folder $sourceField; $baselineField.Text=Join-Path $sourceField.Text 'updater\baselines\1.0.0.json' })
[void](Add-Label $buildPage '基线清单（默认 1.0.0，制作可跳版本的累计小更新包）' 22 87 790)
if (!$BaselinePath -and $SourcePath) { $BaselinePath=Join-Path $SourcePath 'updater\baselines\1.0.0.json' }
$baselineField=Add-Field $buildPage 22 114 684 $BaselinePath
$baselineBrowse=Add-Button $buildPage '选择清单' 722 109 106; $baselineBrowse.Anchor='Top,Right'
$baselineBrowse.add_Click({
    $d=New-Object Windows.Forms.OpenFileDialog; $d.Filter='基线清单 (*.json)|*.json'
    if ($d.ShowDialog($form) -eq 'OK') { $baselineField.Text=$d.FileName }; $d.Dispose()
})
[void](Add-Label $buildPage '新版本号' 22 153 160)
if (!$Version) {
    try { $v=[version](Get-AyakaInstalledVersion $SourcePath); $Version=('{0}.{1}.{2}' -f $v.Major,$v.Minor,([Math]::Max(0,$v.Build)+1)) }
    catch { $Version='1.1.0' }
    if ($Version -eq '1.0.1') { $Version='1.1.0' }
}
$versionField=Add-Field $buildPage 22 181 160 $Version; $versionField.Anchor='Top,Left'
$buildHint=Add-Label $buildPage '不包含运行环境、3D 素材或任何大型语言/语音模型。' 202 185 620
$buildHint.ForeColor=$goldColor
[void](Add-Label $buildPage '更新说明' 22 222 760)
$notesField=Add-Field $buildPage 22 250 806 $Notes; $notesField.Multiline=$true; $notesField.Height=54
$notesField.ScrollBars='Vertical'
$buildButton=Add-Button $buildPage '生成更新包' 22 322 156 $true
$openOutput=Add-Button $buildPage '打开输出目录' 192 322 156; $openOutput.Enabled=$false
$script:lastOutput=''
$openOutput.add_Click({ if ($script:lastOutput) { Start-Process -FilePath explorer.exe -ArgumentList ('/select,"'+$script:lastOutput+'"') } })

$status=Add-Label $form '就绪 · 更新包请仅从可信来源获取。' 32 552 840 24; $status.ForeColor=$accentColor
$progress=New-Object Windows.Forms.ProgressBar; $progress.Location=New-Object Drawing.Point(30,583)
$progress.Size=New-Object Drawing.Size(860,5); $progress.Anchor='Top,Left,Right'; $form.Controls.Add($progress)
$logBox=New-Object Windows.Forms.TextBox; $logBox.Location=New-Object Drawing.Point(30,602)
$logBox.Size=New-Object Drawing.Size(860,100); $logBox.Anchor='Top,Bottom,Left,Right'; $logBox.Multiline=$true
$logBox.ReadOnly=$true; $logBox.ScrollBars='Vertical'; $logBox.BackColor=$fieldColor; $logBox.ForeColor=$mutedColor
$logBox.BorderStyle='FixedSingle'; $form.Controls.Add($logBox)
function Update-PackageSummary {
    if (!$packageField.Text -or !(Test-Path -LiteralPath $packageField.Text)) { return }
    try {
        $m=Get-AyakaPackageInfo $packageField.Text
        $current='未选择'; if ($targetField.Text) { $current=Get-AyakaInstalledVersion $targetField.Text }
        $summary.Text="当前 $current  →  更新包 $($m.version)   ·   $(@($m.files).Count) 个代码文件`r`n$($m.notes)"
    } catch { $summary.Text='无法读取更新包：'+$_.Exception.Message }
}
function Invoke-UiOperation([scriptblock]$Action,[string]$Message) {
    if ($script:busy) { return }
    $script:busy=$true; $tabs.Enabled=$false; $progress.Style='Marquee'; $status.ForeColor=$accentColor; $status.Text=$Message
    $logger={ param($line) $logBox.AppendText($line+"`r`n"); $logBox.SelectionStart=$logBox.Text.Length; $logBox.ScrollToCaret(); [Windows.Forms.Application]::DoEvents() }
    try { & $Action $logger }
    catch { Show-AyakaError $_ }
    finally { $script:busy=$false; $tabs.Enabled=$true; $progress.Style='Blocks'; $progress.Value=100 }
}
$installButton.add_Click({
    if ([Windows.Forms.MessageBox]::Show($form,'将校验更新包、备份旧文件并更新所选目录。完成后请重新启动游戏。是否继续？','安装更新','YesNo','Question') -ne 'Yes') { return }
    Invoke-UiOperation {
        param($logger)
        $result=Install-AyakaUpdate -TargetPath $targetField.Text -PackagePath $packageField.Text -StopRunning:$stopCheck.Checked -Log $logger
        $status.Text="更新完成 · 版本 $($result.Version) · $($result.Files) 个文件。请重新启动游戏并按 Ctrl+F5。"
        $status.ForeColor=[Drawing.Color]::FromArgb(162,216,191)
        $logBox.AppendText("备份：$($result.Backup)`r`n"); Update-PackageSummary
    } '正在验证、备份并更新，请勿关闭…'
})
$restoreButton.add_Click({
    if ([Windows.Forms.MessageBox]::Show($form,'将恢复本目录最近一次更新前的代码。个人设置保持不变。是否继续？','恢复上次更新','YesNo','Warning') -ne 'Yes') { return }
    Invoke-UiOperation {
        param($logger)
        $result=Restore-AyakaUpdate -TargetPath $targetField.Text -StopRunning:$stopCheck.Checked -Log $logger
        $status.Text="已恢复到 $($result.Version)，请重新启动游戏。"; Update-PackageSummary
    } '正在恢复备份，请勿关闭…'
})
$buildButton.add_Click({
    try {
        if (!(Test-Path -LiteralPath (Join-Path $sourceField.Text 'ayaka-galgame\index.html') -PathType Leaf) -or
            !(Test-Path -LiteralPath (Join-Path $sourceField.Text 'ayaka-tts\tts_server.py') -PathType Leaf)) { throw 'Select the AYAKA root folder.' }
        $outFolder=Join-Path ([IO.Path]::GetFullPath($sourceField.Text)) 'updates'
        [IO.Directory]::CreateDirectory($outFolder) | Out-Null
    } catch { Show-AyakaError $_; return }
    $d=New-Object Windows.Forms.SaveFileDialog; $d.Filter='AYAKA 更新包 (*.zip)|*.zip'
    $d.FileName='AYAKA_Update_'+$versionField.Text+'.zip'; $d.OverwritePrompt=$true
    $d.InitialDirectory=$outFolder
    if ($d.ShowDialog($form) -ne 'OK') { $d.Dispose(); return }; $chosen=$d.FileName; $d.Dispose()
    Invoke-UiOperation {
        param($logger)
        $result=New-AyakaUpdatePackage -SourcePath $sourceField.Text -BaselinePath $baselineField.Text -OutputPath $chosen -Version $versionField.Text -Notes $notesField.Text -Log $logger
        $script:lastOutput=$result.Path; $openOutput.Enabled=$true
        $status.Text=('已生成 {0} · {1} 个文件 · {2:N1} KB，只需分享这个 ZIP。' -f $result.Version,$result.Files,($result.Bytes/1KB))
        $logBox.AppendText("输出：$($result.Path)`r`n")
    } '正在比较代码并制作增量更新包…'
})
$form.add_FormClosing({ param($sender,$event) if ($script:busy) { $event.Cancel=$true } })
Set-AyakaView $View
Update-PackageSummary
if ($CapturePath) {
    $form.ShowInTaskbar=$false; $form.Opacity=0; $form.StartPosition='Manual'
    $form.Location=New-Object Drawing.Point(-30000,-30000)
    $form.Show(); [Windows.Forms.Application]::DoEvents(); $form.PerformLayout()
    $bitmap=New-Object Drawing.Bitmap($form.Width,$form.Height)
    $form.DrawToBitmap($bitmap,(New-Object Drawing.Rectangle(0,0,$form.Width,$form.Height)))
    $bitmap.Save([IO.Path]::GetFullPath($CapturePath),[Drawing.Imaging.ImageFormat]::Png); $bitmap.Dispose(); $form.Dispose()
} else { [void]$form.ShowDialog(); $form.Dispose() }
