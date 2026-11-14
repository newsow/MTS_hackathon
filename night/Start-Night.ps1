# Run manually on the laptop. This file is NOT executed during preparation.
[CmdletBinding()]
param([string]$Python = '')
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
if (!$Python) { $Python = Join-Path $repo 'baselines/.venv/Scripts/python.exe' }
if (!(Test-Path -LiteralPath $Python)) { throw 'Set -Python to an existing Python 3.10+ interpreter.' }
$root = '/srv/mlteam/night_20261115_codex_01'
$remotePython = '/srv/mlteam/git/MTS_hachathon_fast/.venv/bin/python'
$sshArgs = @('-T','-o','BatchMode=yes','-o','ClearAllForwardings=yes','lan-server-h2-ger')
$backup = Join-Path $PSScriptRoot 'backup/night_20261115_codex_01'
$work = Join-Path $PSScriptRoot 'work'
New-Item -ItemType Directory -Force -Path $work | Out-Null
Push-Location $repo
try {
    Write-Host '1/4 Checking pinned code, all input/model hashes, two idle GPUs and disk reserve...'
    & ssh @sshArgs "cd $root && $remotePython -m night.validate --root $root"
    if ($LASTEXITCODE -ne 0) { throw 'Server validation failed; no training started.' }
    Write-Host '2/4 Completing and verifying initial off-server backup (may take a while)...'
    & $Python -u -m night.backup --root $root --local $backup --once
    if ($LASTEXITCODE -ne 0) { throw 'Initial backup failed; no training started.' }
    Write-Host '3/4 Starting background backup. Keep this laptop awake and online.'
    $backupArgs = "-u -m night.backup --root $root --local `"$backup`""
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $process = Start-Process -FilePath $Python -ArgumentList $backupArgs -WorkingDirectory $repo -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $work "backup-$stamp.out.log") -RedirectStandardError (Join-Path $work "backup-$stamp.err.log")
    $process.Id | Set-Content (Join-Path $work 'backup.pid')
    Start-Sleep -Seconds 2
    if ($process.HasExited) { throw 'Backup process exited; no training started. Read backup logs.' }
    Write-Host '4/4 Starting the complete queue in tmux; closing SSH will not stop it.'
    & ssh @sshArgs "cd $root && tmux new-session -d -s codex-night-queue '$remotePython -u -m night.queue --root $root >> queue.log 2>&1'"
    if ($LASTEXITCODE -ne 0) { throw 'Queue launch failed or tmux session already exists; inspect server before retrying.' }
    $ready = $false
    for ($attempt = 0; $attempt -lt 10; $attempt++) {
        Start-Sleep -Seconds 2
        & ssh @sshArgs "tmux has-session -t codex-night-queue && test -f $root/queue_status.json && cat $root/queue_status.json"
        if ($LASTEXITCODE -eq 0) { $ready = $true; break }
    }
    if (!$ready) { throw 'Queue has not confirmed startup. Read queue.log; do not blindly start another copy.' }
    Write-Host 'Launch requested. Check queue_status.json for actual job states; this is not completion.'
} finally { Pop-Location }
