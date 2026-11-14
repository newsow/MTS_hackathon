# Manual server-only start. No local Python or overnight laptop required.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$root = '/srv/mlteam/night_20261115_codex_01'
$python = '/srv/mlteam/git/MTS_hachathon_fast/.venv/bin/python'
& ssh -T -o BatchMode=yes -o ClearAllForwardings=yes lan-server-h2-ger "cd $root && $python -m night.server --root $root start"
if ($LASTEXITCODE -ne 0) { throw 'Server start failed; inspect tmux/server.log before retrying.' }
Write-Host 'Server session created. Initial checks, mirror and training run on the server. You may disconnect and turn off the laptop.'
Write-Host 'Check server_status.json for actual progress; session creation is not successful completion.'
