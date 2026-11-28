# Download Qwen3-ASR-0.6B int8 ONNX files for sherpa-onnx from ModelScope.
# Usage:  powershell -ExecutionPolicy Bypass -File .\download_model.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Base = "https://www.modelscope.cn/models/zengshuishui/Qwen3-ASR-onnx/resolve/master"

$Files = @(
    @{ Url = "$Base/model_0.6B/conv_frontend.onnx";   Out = "models\conv_frontend.onnx" },
    @{ Url = "$Base/model_0.6B/encoder.int8.onnx";    Out = "models\encoder.int8.onnx" },
    @{ Url = "$Base/model_0.6B/decoder.int8.onnx";    Out = "models\decoder.int8.onnx" },
    @{ Url = "$Base/tokenizer/vocab.json";            Out = "tokenizer\vocab.json" },
    @{ Url = "$Base/tokenizer/merges.txt";            Out = "tokenizer\merges.txt" },
    @{ Url = "$Base/tokenizer/tokenizer_config.json"; Out = "tokenizer\tokenizer_config.json" }
)

New-Item -ItemType Directory -Force -Path "$Root\models", "$Root\tokenizer" | Out-Null

foreach ($f in $Files) {
    $dest = Join-Path $Root $f.Out
    if (Test-Path $dest) {
        Write-Host "skip  $($f.Out)"
        continue
    }
    Write-Host "fetch $($f.Out)"
    curl.exe -L --fail --retry 3 --progress-bar -o $dest $f.Url
    if ($LASTEXITCODE -ne 0) { throw "download failed: $($f.Url)" }
}

# Optional: silero VAD for splitting long audio (from GitHub releases).
# Skip silently if GitHub is unreachable; transcribe.py still works without it.
$VadDest = Join-Path $Root "models\silero_vad.onnx"
if (-not (Test-Path $VadDest)) {
    Write-Host "fetch models\silero_vad.onnx (optional)"
    curl.exe -L --fail --retry 2 --max-time 120 -o $VadDest `
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
    if ($LASTEXITCODE -eq 0) {
        $hash = (Get-FileHash $VadDest -Algorithm SHA256).Hash
        if ($hash -ne "9E2449E1087496D8D4CABA907F23E0BD3F78D91FA552479BB9C23AC09CBB1FD6") {
            Write-Warning "silero_vad.onnx hash mismatch, deleting it"
            Remove-Item $VadDest -Force
        }
    } else {
        Write-Warning "silero VAD download failed (optional, ignored)"
        Remove-Item $VadDest -Force -ErrorAction SilentlyContinue
    }
}

Write-Host ""
Write-Host "Done. Model files:"
Get-ChildItem "$Root\models", "$Root\tokenizer" | Select-Object Name, Length
