@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -Command "$c = Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue; if ($c) { $c | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue; Write-Host ('Stopped local service, PID ' + $_.OwningProcess) } } else { Write-Host 'Service is not running on port 8765' }"
ping -n 2 127.0.0.1 >nul 2>&1
