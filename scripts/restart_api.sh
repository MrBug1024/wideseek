#!/usr/bin/env bash
# Restart the WideSeek API (dev helper). Usage: bash scripts/restart_api.sh
cd "$(dirname "$0")/.."
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*uvicorn*wideseek.api*' -and \$_.Name -like 'python*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }" >/dev/null 2>&1
sleep 1
PY_BIN=""
for cand in "D:/anaconda3/envs/wideseek/python.exe" "D:/miniconda3/envs/wideseek/python.exe" "$(command -v python 2>/dev/null)"; do
  if [ -n "$cand" ] && [ -x "$cand" ]; then
    PY_BIN="$cand"
    break
  fi
done
PYTHONIOENCODING=utf-8 "$PY_BIN" -m uvicorn wideseek.api.app:app --host 127.0.0.1 --port 8000 > data/logs_api.log 2>&1 &
for i in $(seq 1 40); do curl -s -o /dev/null http://127.0.0.1:8000/health 2>/dev/null && break; sleep 1; done
echo "API: $(curl -s http://127.0.0.1:8000/health | head -c 160)"
