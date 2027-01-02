# Guardian IA · GIACPE — Inteligencia Artificial

Servicio de análisis de vídeo de **Guardian IA**, una plataforma de apoyo a la gestión de alertas e incidencias mediante análisis de vídeo por inteligencia artificial y supervisión humana.

Este repositorio contiene el pipeline Python que recibe trabajos de Spring, ejecuta modelos de detección y análisis contextual y devuelve resultados, eventos y evidencias. No gestiona las reglas de negocio ni decide la prioridad de las alertas.

> Estado: MVP en desarrollo. Documentación inicial, pendiente de completar a medida que se consolide el despliegue.

## Repositorios del proyecto

| Componente | Repositorio | Responsabilidad |
| --- | --- | --- |
| Backend | [GIACPE](https://github.com/Enzo979899/GIACPE) | API, dominio, seguridad, datos e integración |
| Frontend | [GIACPE-Frontend](https://github.com/Enzo979899/GIACPE-Frontend) | Consola web de operaciones |
| IA (este repositorio) | [GIACPE-IA](https://github.com/Enzo979899/GIACPE-IA) | Análisis de vídeo y entrega de detecciones |

## Alcance del MVP

- Recepción de trabajos de análisis de vídeo pregrabado mediante HTTP interno.
- Descarga autenticada y temporal del MP4 desde Spring.
- Detecciones mediante YOLO11m y Roboflow, revisadas contextualmente con Qwen3-VL.
- Normalización de resultados, seguimiento de situaciones y generación de capturas, clips e informe automático.
- Envío autenticado de estados, eventos y evidencias al backend.
- Registro duradero de entregas pendientes, con reintentos y recuperación de trabajos.

Qwen puede validar, suprimir o dejar pendiente de revisión humana una señal candidata. No genera alertas operativas por sí solo ni sustituye la decisión de los operadores. El backend calcula las prioridades, decide el ciclo de vida y conserva los datos y evidencias.

## Tecnologías

- Python 3.11, PyTorch con CUDA 12.6, TorchVision.
- Ultralytics YOLO11m, Qwen3-VL-2B-Instruct y Transformers.
- Roboflow Inference Server GPU, OpenCV, PyAV y FFmpeg.
- SQLite para la cola local de entregas pendientes.
- Docker Compose, GPU NVIDIA y unittest.

Las versiones concretas de las dependencias se encuentran en [requirements.txt](requirements.txt).

## Estructura

```text
giacpe_ai/
├── domain.py        # Trabajos, señales, evidencias y resultados
├── ports.py         # Interfaces de modelos e integración
├── application.py   # Coordinación del análisis
├── adapters/        # YOLO11m, Roboflow, Qwen y evidencia de vídeo
├── tracking.py      # Seguimiento de observaciones
├── sampling.py      # Muestreo de vídeo
├── infrastructure.py # Gateway HTTP hacia Spring
├── outbox.py        # Persistencia de entregas pendientes
├── worker.py        # Ejecución de trabajos
└── http.py          # Recepción HTTP y recuperación
docs/contracts/      # Contratos y esquemas JSON
scripts/             # Inicialización de volumen de modelos
tests/               # Pruebas automatizadas
```

La entrada de producto es `python -m giacpe_ai.http`, iniciada por Compose. El archivo `main.py` no es el punto de entrada del worker.

## Arranque en local

### Requisitos

- Docker Desktop con contenedores Linux, Compose v2 y acceso a GPU NVIDIA (en Windows, backend WSL2 y controlador compatible).
- Los pesos YOLO11m, Qwen3-VL-2B-Instruct y la caché offline del modelo Roboflow.
- Backend GIACPE en ejecución y accesible desde Python.

El servicio de IA se ejecuta en dos contenedores: `python` y `roboflow`. Roboflow permanece en la red privada; Python requiere una conexión privada con Spring.

```powershell
git clone https://github.com/Enzo979899/GIACPE-IA.git
cd GIACPE-IA
# Para trabajar sobre la rama de desarrollo:
git switch dev
```

### Preparar los modelos

Los pesos no se versionan en Git. El script de inicialización de Windows espera esta estructura local:

```text
models/
└── Qwen3-VL-2B-Instruct/
    └── config.json (y el resto de archivos del modelo)
yolo11m.pt
scripts/seed-volumes.ps1
```

Si el volumen de modelos todavía no está preparado:

```powershell
.\scripts\seed-volumes.ps1
```

El volumen externo `giacpe_ia_roboflow_cache` debe existir y contener previamente la caché compatible con `weapons-detection-t9v67/1`. Roboflow arranca con `OFFLINE_MODE=true`. Crear un volumen vacío no instala el modelo.

```powershell
docker volume inspect giacpe_ia_models giacpe_ia_roboflow_cache
```

### Configurar la integración

Copia `.env.example` como `.env` y establece para Spring en el host:

```powershell
Copy-Item .env.example .env
```

```dotenv
SPRING_BASE_URL=http://host.docker.internal:8080
SPRING_VERIFY_TLS=true
```

El backend ejecutado en el host debe tener `GIACPE_AI_BASE_URL=http://localhost:8090` y `GIACPE_VIDEO_DOWNLOAD_BASE_URL=http://host.docker.internal:8080`. La URL de descarga debe coincidir con `SPRING_BASE_URL` del worker (sin barra final).

La ejecución inicial de un vídeo pregrabado usa un token de trabajo generado por Spring. Para recuperación persistente tras interrupciones y para fuentes de cámara con autenticación propia, el código de recuperación actual requiere además credenciales de cámara válidas.

### Iniciar los servicios

```powershell
docker compose -f compose.yaml -f compose.local.yaml up -d --build
docker compose -f compose.yaml -f compose.local.yaml ps
docker compose -f compose.yaml -f compose.local.yaml logs -f python
```

El Compose base crea una red interna sin puertos publicados. El complemento local añade una red bridge a Python y publica exclusivamente `127.0.0.1:8090`, para Spring ejecutado en el mismo host. Roboflow se alcanza internamente en `http://roboflow:9001/infer/object_detection`.

Comprueba que Python dispone de GPU antes de lanzar trabajos:

```powershell
docker compose exec python python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Sin GPU CUDA')"
```

Qwen requiere CUDA. Verifica también las dependencias, los pesos y la caché de Roboflow mediante un análisis de prueba autorizado.

## Configuración

| Variable | Uso / valor por defecto |
| --- | --- |
| `SPRING_BASE_URL` | URL del backend accesible desde Python; obligatoria |
| `SPRING_VERIFY_TLS` | Verificación TLS, `true` por defecto en Compose; mantenerla activa en producción |
| `SPRING_CAMERA_TOKEN` | Token de cámara para autenticación propia/recuperación |
| `SPRING_CAMERA_TOKENS_JSON` | Mapa JSON de UUID de cámara a token, para varias cámaras |
| `GIACPE_PENDING_DB` | Archivo SQLite duradero; en Docker: `/app/state/pending.sqlite3` |
| `GIACPE_AI_HOST`, `GIACPE_AI_PORT` | Dirección de escucha y puerto HTTP (8090 por defecto) |
| `GIACPE_MODEL_DIR` | Directorio de pesos: `/app/models` |
| `GIACPE_ANALYZERS` | Modelos habilitados: `yolo11m,roboflow,qwen` por defecto |
| `YOLO_CONFIDENCE` | Confianza YOLO por defecto: `0.50` |
| `ROBOFLOW_INFERENCE_URL` | Endpoint interno de Roboflow |
| `ROBOFLOW_MODEL_ID`, `ROBOFLOW_CONFIDENCE` | Modelo y umbral configurados en Compose |

Las variables de Spring están declaradas en el servicio Python del Compose. Si necesitas personalizar otras opciones, incorpóralas al entorno del contenedor mediante un override; no todas las variables leídas por Python se transfieren automáticamente desde `.env`.

Nunca guardar tokens, modelos, vídeos, capturas ni resultados reales en Git. El worker guarda solo la cola de trabajo y entregas pendientes; esta puede contener evidencias temporales y requiere protección.

## Contratos e integración

Consulta [docs/contracts/README.md](docs/contracts/README.md) y los esquemas JSON asociados.

```text
Spring → POST /api/analysis-jobs → Python IA
Spring ← descarga autenticada del vídeo ← Python
                         Python → YOLO / Roboflow / Qwen
Spring ← estados, detecciones, evidencias, informe ← Python
```

El receptor HTTP acepta el sobre `analysis-job` v1 (JSON de hasta 64 KiB con Content-Length). El HTTP 202 confirma la aceptación del trabajo, no el resultado final. Python devuelve los eventos de detección y su seguimiento normalizado; Spring es responsable de la persistencia, la prioridad y el estado operativo. Las evidencias sin una asociación inequívoca se conservan como no asociadas al trabajo.

Para la reproducción visual, Python convierte los recuadros observados por YOLO11m y Roboflow a coordenadas relativas del vídeo y entrega lotes de hasta 200 observaciones a `PUT /api/video-analysis/jobs/{id}/detections/{sequence}` con el token del trabajo. Cada observación contiene identificador estable, índice de fotograma, segundo relativo, tipo, modelo, confianza y rectángulo `[xMin, yMin, xMax, yMax]`. PyAV obtiene los tiempos de presentación del MP4, incluidos vídeos de frecuencia variable; si no está instalado, se usa la frecuencia nominal. El resultado contextual de Qwen permanece separado de cada recuadro.

YOLO11m y Roboflow publican los lotes durante el procesamiento, con secuencias crecientes para todo el trabajo. También envían a `PUT /api/video-analysis/jobs/{id}/progress` el segundo cubierto cada cinco segundos de vídeo, aunque no haya recuadros. La fase `CONTEXT` indica que Qwen está revisando el resultado. Despliega primero el backend con las migraciones V44 y V45, después este worker y finalmente el frontend; las pruebas locales sin modelos usan dobles y deben complementarse con un vídeo real en el host GPU.

La cola SQLite conserva los sobres sin token de vídeo y las entregas pendientes, reutilizando identificadores en los reintentos. Para recuperar un trabajo cuyo token de vídeo ya no está en memoria, Python solicita a Spring un token nuevo mediante su autenticación de cámara. Mantener una única instancia del worker y conservar su volumen.

## Pruebas

Con el entorno Docker preparado:

```powershell
docker compose run --rm --no-deps python python -m unittest discover -s tests -v
```

Las pruebas cubren contratos, coordinación de modelos, revisión contextual, HTTP, cola duradera y seguimiento. Usan dobles de prueba cuando corresponde. Una ejecución correcta de las pruebas no sustituye la validación del pipeline completo con GPU, modelos y una instancia de Spring de pruebas.

## Despliegue

El servicio de análisis está pensado para ejecutarse en el equipo con GPU NVIDIA. No es necesario instalar los modelos en el servidor que alberga la consola web.

| Volumen | Contenido |
| --- | --- |
| `giacpe_ia_models` (externo) | Pesos de YOLO y Qwen; montaje de solo lectura |
| `giacpe_ia_roboflow_cache` (externo) | Caché offline de Roboflow |
| `giacpe_ia_pending` | SQLite y entregas pendientes; conservar entre reinicios |

El Compose base mantiene ambos servicios en una red interna. Si Spring está en otro host, hay que definir una ruta privada entre el servidor y la máquina de IA en ambas direcciones. El receptor de trabajos no debe publicarse en Internet, ni Roboflow debe estar accesible desde fuera de su red.

Antes de automatizar el despliegue:

- Comprobar la GPU y fijar las imágenes/modelos de producción; Roboflow utiliza actualmente una etiqueta `latest`.
- Verificar las URLs de Spring y Python, autenticación de trabajo y credenciales de recuperación: probar reinicios con entregas en curso.
- Conservar los volúmenes externos y la cola; no usar `docker compose down -v` en entornos con entregas pendientes.
- Establecer controles de salud y logs sin credenciales ni datos de vídeo.
- Crear el workflow de GitHub para pruebas y construcción de imágenes; desplegar en el host GPU autorizado mediante un mecanismo privado y verificable.

## Flujo de trabajo

- `feature/*`: desarrollo de funcionalidades y correcciones.
- `dev`: integración y validación del MVP.
- `main`: versiones estables destinadas a despliegue.

Los cambios se integran mediante pull requests. La automatización de producción está pendiente de definición.
