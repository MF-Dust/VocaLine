@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"
set "EXTRA=%*"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$c = Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue; if ($c) { Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue }; $a = @('tools\serve.py','8765'); if ($env:EXTRA) { $a += ($env:EXTRA -split '\s+') }; Start-Process -WindowStyle Hidden -FilePath $env:PY -ArgumentList $a -WorkingDirectory '%CD%'; Start-Sleep -Milliseconds 900; Start-Process 'http://127.0.0.1:8765/'"
