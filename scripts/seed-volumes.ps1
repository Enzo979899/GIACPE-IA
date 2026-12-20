$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$qwenConfig = Join-Path $projectRoot 'models\Qwen3-VL-2B-Instruct\config.json'
$yoloModel = Join-Path $projectRoot 'yolo11m.pt'

if (-not (Test-Path -LiteralPath $qwenConfig)) {
    throw "No se encuentra el modelo Qwen3-VL en $qwenConfig"
}
if (-not (Test-Path -LiteralPath $yoloModel)) {
    throw "No se encuentra el peso YOLO11m en $yoloModel"
}

docker volume create giacpe_ia_models | Out-Null
docker volume create giacpe_ia_videos | Out-Null
docker volume create giacpe_ia_results | Out-Null

docker run --rm `
    -v "${projectRoot}\models:/source/models:ro" `
    -v "${projectRoot}\yolo11m.pt:/source/yolo11m.pt:ro" `
    -v giacpe_ia_models:/target `
    alpine:latest `
    sh -c 'mkdir -p /target/Qwen3-VL-2B-Instruct; cp -an /source/models/. /target/; cp -f /source/yolo11m.pt /target/yolo11m.pt'

docker run --rm `
    -v "${projectRoot}\videos:/source:ro" `
    -v giacpe_ia_videos:/target `
    alpine:latest `
    sh -c 'cp -an /source/. /target/'

docker run --rm `
    -v "${projectRoot}\results:/source:ro" `
    -v giacpe_ia_results:/target `
    alpine:latest `
    sh -c 'cp -an /source/. /target/'

Write-Host 'Volúmenes inicializados. Se conserva únicamente YOLO11m.'
