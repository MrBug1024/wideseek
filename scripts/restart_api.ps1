# Restart the WideSeek API on Windows PowerShell. Usage: .\scripts\restart_api.ps1
$ErrorActionPreference = "SilentlyContinue"
Set-Location (Split-Path $PSScriptRoot -Parent)

Get-CimInstance Win32_Process |
    Where-Object { ($_.CommandLine -like '*uvicorn*wideseek.api*' -or $_.CommandLine -like '*wideseek.cli*serve*') -and $_.Name -like 'python*' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force }

Start-Sleep -Seconds 1

$pyCandidates = @(
    "D:\anaconda3\envs\wideseek\python.exe",
    "D:\miniconda3\envs\wideseek\python.exe",
    (Get-Command python -ErrorAction SilentlyContinue).Source
)
$py = $pyCandidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
if (-not $py) {
    Write-Error "Could not find python interpreter for wideseek."
    exit 1
}

New-Item -ItemType Directory -Force -Path "data" | Out-Null
$env:PYTHONIOENCODING = "utf-8"
& $py -c "from wideseek.searxng_mgr import is_running, start; print('SearXNG:', is_running() or start())"
Start-Process -FilePath $py -ArgumentList "-m", "uvicorn", "wideseek.api.app:app", "--host", "127.0.0.1", "--port", "8000" `
    -RedirectStandardOutput "data\logs_api.log" -RedirectStandardError "data\logs_api_err.log" -WindowStyle Hidden

for ($i = 0; $i -lt 30; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 2
        if ($resp.status -eq "ok") {
            Write-Host ("API ready: " + ($resp | ConvertTo-Json -Compress))
            exit 0
        }
    } catch {}
    Start-Sleep -Milliseconds 500
}
Write-Warning "API did not respond within timeout. Check data\logs_api.log and data\logs_api_err.log."
