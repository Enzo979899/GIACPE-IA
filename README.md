# GIACPE-AI

Entorno Docker para YOLO11m, Qwen3-VL y Roboflow Inference Server.

## Rutas y servicios

Dentro de Docker, los scripts usan `/app` como raíz del proyecto. Los datos se mantienen en
volúmenes persistentes:

- `giacpe_ia_models`: Qwen3-VL-2B-Instruct y `yolo11m.pt`.
- `giacpe_ia_videos`: vídeos de entrada.
- `giacpe_ia_results`: resultados.

Roboflow se alcanza mediante Docker DNS:

```text
http://roboflow:9001/infer/object_detection
```

No se publican puertos al host. `127.0.0.1` no debe usarse para conectar desde Python a
Roboflow dentro de Compose.

## Preparación

Desde PowerShell, con Docker Desktop iniciado:

```powershell
.\scripts\seed-volumes.ps1
docker compose up -d --build
```

La GPU se puede comprobar sin procesar vídeos:

```powershell
docker compose run --rm --no-deps python python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Qwen exige CUDA y detiene la ejecución si no detecta una GPU NVIDIA. Roboflow usa la URL
configurada en `ROBOFLOW_INFERENCE_URL`, que se puede sobreescribir para una ejecución local.
