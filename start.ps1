# start.ps1 — launch the vectorless RAG server on Windows

Set-Location $PSScriptRoot

Write-Host "--- Vectorless RAG Startup ---" -ForegroundColor Magenta

# 1. Check Python and dependencies
Write-Host "Checking dependencies..." -ForegroundColor Cyan
$has_fastapi = python -c "import fastapi; print('ok')" 2>$null
if ($has_fastapi -ne "ok") {
    Write-Host "Installing missing dependencies..." -ForegroundColor Yellow
    pip install -r backend/requirements.txt
}

# 2. Check if Ollama is running
Write-Host "Checking Ollama..." -ForegroundColor Cyan
try {
    $response = Invoke-WebRequest -Uri "http://localhost:11434/api/tags" -UseBasicParsing -ErrorAction Stop
} catch {
    Write-Host "⚠️  Ollama is not running or not responding at localhost:11434" -ForegroundColor Red
    Write-Host "Please start the Ollama application and try again." -ForegroundColor Yellow
    exit 1
}

# 3. Ensure model is pulled (this might take a while)
$MODEL = "deepseek-r1:1.5b"
Write-Host "Ensuring model $MODEL is available (this may take a few minutes if first time)..." -ForegroundColor Cyan
ollama pull $MODEL

# 4. Launch Backend
Write-Host "`n🚀 Starting server at http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "The web interface should open automatically." -ForegroundColor Gray

# Open browser in background
Start-Process "http://127.0.0.1:8000"

Set-Location backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000



