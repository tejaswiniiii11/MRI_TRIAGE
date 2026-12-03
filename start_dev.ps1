# Convenience local development launcher for Neuro Triage (Module 1)
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $RootDir "backend"
$FrontendDir = Join-Path $RootDir "frontend"

Write-Host "Starting Neuro Triage Module 1 Development Stack..." -ForegroundColor Cyan
Write-Host "  Backend  (FastAPI): http://127.0.0.1:8000 (Docs: /docs)" -ForegroundColor Gray
Write-Host "  Frontend (Angular): http://localhost:4200" -ForegroundColor Gray

$backendProc = Start-Process -FilePath "python" `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--reload", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $BackendDir `
    -PassThru

try {
    Set-Location $FrontendDir
    npm start
}
finally {
    if ($backendProc -and -not $backendProc.HasExited) {
        Write-Host "`nStopping FastAPI backend (PID $($backendProc.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
    }
}
