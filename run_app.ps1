$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

$ollamaPath = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
$ollamaModels = [Environment]::GetEnvironmentVariable("OLLAMA_MODELS", "User")
if ($ollamaModels) {
    $env:OLLAMA_MODELS = $ollamaModels
}

if (Test-Path $ollamaPath) {
    $ollamaDir = Split-Path $ollamaPath -Parent
    if (-not (($env:PATH -split ";") -contains $ollamaDir)) {
        $env:PATH = "$ollamaDir;$env:PATH"
    }

    try {
        $null = & $ollamaPath --version 2>&1
        $ollamaRunning = Get-Process -Name "ollama" -ErrorAction SilentlyContinue
        if (-not $ollamaRunning) {
            Start-Process -FilePath $ollamaPath -ArgumentList "serve" -WindowStyle Hidden | Out-Null
        }
    } catch {
        Write-Host "Ollama is installed but not fully ready yet. Built-in analyses will still work." -ForegroundColor Yellow
    }
}

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (Test-Path $venvPython) {
    & $venvPython -m streamlit run app.py
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    py -3 -m streamlit run app.py
} else {
    python -m streamlit run app.py
}
