param(
    [int]$Port = 0,
    [switch]$SkipOllamaCheck,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (Test-Path -LiteralPath $venvPython) {
    $pythonExe = $venvPython
} else {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        throw "未找到 Python。请先安装 Python，然后在项目根目录创建 .venv。"
    }
    $pythonExe = $pythonCommand.Source
}

try {
    & $pythonExe -c "import fastapi, uvicorn, requests, yaml" | Out-Null
} catch {
    throw "依赖不完整。请先执行：.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt"
}

if (-not $SkipOllamaCheck) {
    $ollamaCommand = Get-Command ollama -ErrorAction SilentlyContinue
    if (-not $ollamaCommand) {
        throw "未找到 Ollama。请先安装并启动 Ollama，然后执行 ollama pull qwen3:4b。"
    }

    $modelList = (& $ollamaCommand.Source list 2>&1 | Out-String)
    if ($modelList -notmatch "(?m)^qwen3:4b\s") {
        throw "未找到 qwen3:4b。请先执行：ollama pull qwen3:4b"
    }

    try {
        Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/version" -TimeoutSec 3 | Out-Null
    } catch {
        throw "Ollama 服务未运行。请先打开 Ollama 应用或执行 ollama serve。"
    }
}

$displayPort = if ($Port -gt 0) { $Port } else { 8010 }
Write-Host "正在启动本地 Kubernetes 客服 Agent..."
Write-Host "页面地址：http://127.0.0.1:$displayPort/"
Push-Location -LiteralPath $projectRoot
try {
    $startArguments = @("-X", "utf8", "scripts\start_web.py")
    if ($Port -gt 0) {
        $startArguments += @("--port", "$Port")
    }
    if (-not $NoBrowser) {
        $startArguments += "--open-browser"
    }
    & $pythonExe @startArguments
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
