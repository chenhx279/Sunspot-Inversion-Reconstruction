# 检查 nature-skills 是否已挂载到 Copilot
# 用法: powershell -ExecutionPolicy Bypass -File E:\project_2026\tools\check_skills.ps1

$ErrorActionPreference = 'SilentlyContinue'

function Show-Section($title) {
    Write-Host ""
    Write-Host "=== $title ===" -ForegroundColor Cyan
}

# 1. 技能目录
Show-Section "1. 技能目录 C:\Users\$env:USERNAME\.copilot\skills"
$skillRoot = Join-Path $env:USERPROFILE '.copilot\skills'
if (Test-Path $skillRoot) {
    $dirs = Get-ChildItem $skillRoot -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'SKILL.md') }
    Write-Host ("   已安装技能: {0} 个" -f $dirs.Count) -ForegroundColor Green
    $nature = $dirs | Where-Object { $_.Name -like 'nature-*' }
    Write-Host ("   其中 nature-*: {0} 个" -f $nature.Count) -ForegroundColor Green
    $noSkill = Get-ChildItem $skillRoot -Directory | Where-Object { -not (Test-Path (Join-Path $_.FullName 'SKILL.md')) }
    foreach ($d in $noSkill) {
        $hasFiles = Get-ChildItem $d.FullName -Recurse -File | Select-Object -First 1
        if ($hasFiles) {
            # 有内容却没有 SKILL.md，才是真正的问题
            Write-Host ("   [警告] 有文件但缺 SKILL.md: " + $d.Name) -ForegroundColor Yellow
        } else {
            Write-Host ("   [忽略] 空目录: " + $d.Name) -ForegroundColor DarkGray
        }
    }
} else {
    Write-Host "   [错误] 目录不存在，技能未安装" -ForegroundColor Red
}

# 2. VS Code 设置开关
Show-Section "2. VS Code 设置开关"
$settingsFile = Join-Path $env:APPDATA 'Code\User\settings.json'
if (Test-Path $settingsFile) {
    # settings.json 可能含注释，用正则提取而不是严格解析
    $raw = Get-Content $settingsFile -Raw
    if ($raw -match '"chat\.useAgentSkills"\s*:\s*true') {
        Write-Host "   chat.useAgentSkills = true  (已开启)" -ForegroundColor Green
    } else {
        Write-Host "   chat.useAgentSkills 未开启 -> 技能不会被扫描" -ForegroundColor Red
    }
    if ($raw -match '\.copilot/skills') {
        Write-Host "   chat.agentSkillsLocations 包含 ~/.copilot/skills  (已配置)" -ForegroundColor Green
    } else {
        Write-Host "   chat.agentSkillsLocations 未配置 ~/.copilot/skills（默认位置仍会扫描）" -ForegroundColor Yellow
    }
} else {
    Write-Host "   [错误] 找不到 $settingsFile" -ForegroundColor Red
}

# 3. 最近会话里"实际注入"给模型的技能清单
Show-Section "3. 最近会话实际注入的技能清单"
$stateRoot = Join-Path $env:USERPROFILE '.copilot\session-state'
$sessions = Get-ChildItem $stateRoot -Directory | Where-Object {
    Test-Path (Join-Path $_.FullName 'events.jsonl')
} | Sort-Object { (Get-Item (Join-Path $_.FullName 'events.jsonl')).LastWriteTime } -Descending

$found = $false
foreach ($s in $sessions) {
    $eventsFile = Join-Path $s.FullName 'events.jsonl'
    $text = [System.IO.File]::ReadAllText($eventsFile)
    $m = [regex]::Match($text, '<available_skills>(.*?)</available_skills>', 'Singleline')
    if (-not $m.Success) { continue }

    $body = $m.Groups[1].Value
    # events.jsonl 里是 JSON 转义的字符串，先把 \n 还原成真换行再解析
    $body = $body -replace '\\n', "`n" -replace '\\"', '"'

    $names = [regex]::Matches($body, '(?s)<skill>\s*<name>(.*?)</name>') | ForEach-Object { $_.Groups[1].Value }
    $locs  = [regex]::Matches($body, '(?s)<skill>.*?<location>(.*?)</location>') | ForEach-Object { $_.Groups[1].Value }

    $natureNames = $names | Where-Object { $_ -like 'nature-*' -or $_ -eq 'researchwrite' }
    $time = (Get-Item $eventsFile).LastWriteTime.ToString('MM-dd HH:mm')

    Write-Host ("   会话 {0} ({1})  技能总数={2}  nature 系列={3}" -f $s.Name.Substring(0,8), $time, $names.Count, @($natureNames).Count) `
        -ForegroundColor $(if (@($natureNames).Count -gt 0) { 'Green' } else { 'Gray' })

    if (@($natureNames).Count -gt 0) {
        Write-Host "   nature 系列已挂载的技能:" -ForegroundColor Green
        $natureNames | Sort-Object | ForEach-Object { Write-Host "      - $_" }
        $found = $true
        break
    }
}

if (-not $found) {
    Write-Host "   [提示] 最近会话里没有 nature 技能。" -ForegroundColor Yellow
    Write-Host "   原因通常是这些会话在安装/开启设置之前就已启动——技能清单在会话启动时快照。" -ForegroundColor Yellow
    Write-Host "   请新开一个对话，再运行本脚本。" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "说明: 当前正在运行的对话不会热加载新技能，新开会话才会生效。" -ForegroundColor DarkGray
