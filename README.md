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

El Compose base no publica puertos. El complemento local expone únicamente
Python en `127.0.0.1:8090`. Roboflow permanece en la red interna.

## Preparación

Con Docker Desktop y GPU NVIDIA, comprueba los volúmenes externos
`giacpe_ia_models` y `giacpe_ia_roboflow_cache`. Si falta el primero,
ejecuta `.\scripts\seed-volumes.ps1`. El segundo debe contener la caché
offline de `weapons-detection-t9v67/1`.

### Spring en IntelliJ y Python en Docker Desktop

En el archivo local `.env` de GIACPE-AI configura:

```dotenv
SPRING_BASE_URL=http://host.docker.internal:8080
SPRING_CAMERA_TOKEN=<token de la cámara activa de prueba>
```

El token es el secreto de la cámara (32 bytes aleatorios en Base64 URL sin
relleno, 43 caracteres). Configura su SHA-256 hexadecimal en Spring bajo
`giacpe.detection-ingestion.camera-token-hashes.<UUID de cámara>`. Usa la misma
cámara para la carga. No subas el token a Git. La URL de Spring debe coincidir
con `GIACPE_VIDEO_DOWNLOAD_BASE_URL` del backend. El valor predeterminado
de `GIACPE_AI_BASE_URL` en Spring es `http://localhost:8090`.

Desde PowerShell, en GIACPE-AI:

```powershell
docker compose -f compose.yaml -f compose.local.yaml up -d --build
docker compose -f compose.yaml -f compose.local.yaml ps
```

La carga normal guarda el MP4 y el resultado en PostgreSQL. Para pruebas sin
persistencia, usa una instancia de Spring con una base desechable y sin
volúmenes persistentes de datos. No publiques el receptor HTTP de trabajos en Internet.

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
