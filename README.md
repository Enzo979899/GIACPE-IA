# GIACPE-AI

Pipeline de IA de producto para YOLO11m, Qwen3-VL y Roboflow Inference Server.

## Rutas y servicios

Dentro de Docker, los modelos se mantienen en un volumen persistente:

- `giacpe_ia_models`: Qwen3-VL-2B-Instruct y `yolo11m.pt`.

Los vídeos, evidencias, alertas, resultados e informes pertenecen a Spring. Python
descarga cada vídeo a un directorio temporal durante el trabajo y lo elimina al
terminar. No se montan volúmenes de `videos` ni `results` en el contenedor Python.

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

Configura `SPRING_BASE_URL` y `SPRING_CAMERA_TOKEN` en un `.env` local (excluido de
Git) cuando el endpoint de trabajos esté disponible. El token se envía como
Bearer al endpoint de detecciones, igual que exige el backend. La integración
usa llamadas HTTPS salientes; no se publican puertos.

La GPU se puede comprobar sin procesar vídeos:

```powershell
docker compose run --rm --no-deps python python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Qwen exige CUDA y detiene la ejecución si no detecta una GPU NVIDIA. Roboflow usa la URL
configurada en `ROBOFLOW_INFERENCE_URL`, que se puede sobreescribir para una ejecución local.

## Arquitectura

- `giacpe_ai/domain.py`: contrato neutral de trabajos, señales y documentos de contexto.
- `giacpe_ai/application.py`: coordina modelos y envía el tipo de alerta a Spring.
- `giacpe_ai/infrastructure.py`: transporte HTTPS autenticado, sin reglas de negocio.
- `giacpe_ai/adapters/`: YOLO11m, Roboflow y Qwen son intercambiables.
- `docs/contracts/`: esquemas de `analysis-job` y `detection-event`.

Qwen solo aporta contexto. Los detectores pueden emitir `GUN`, `SMOKE`, `FIRE`,
`FALL` o `ASSAULT`; Spring calcula la prioridad y gestiona el ciclo de vida de
la alerta.

## Ejecutar un trabajo

El worker acepta el JSON del contrato por stdin. El archivo enviado aquí debe
contener solo la referencia temporal al vídeo, no el vídeo ni los resultados:

```powershell
Get-Content .\analysis-job.json -Raw |
  docker compose exec -T python python -m giacpe_ai
```

El JSON de salida es el resumen de la entrega a Spring. Los adaptadores se
seleccionan con `GIACPE_ANALYZERS` (`yolo11m,roboflow,qwen` por defecto).
