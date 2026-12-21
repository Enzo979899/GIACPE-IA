# Contrato Python–Spring

Spring es el dueño de cámaras, vídeos originales, evidencias, alertas, informes y
consulta del frontend. Python recibe un `analysis-job` con una URL temporal y
procesa el vídeo en un directorio temporal. Al terminar, el directorio se elimina.

Python devuelve únicamente eventos normalizados y evidencias en memoria mediante
conexiones HTTPS salientes autenticadas. No decide la prioridad: envía el tipo de
alerta (`GUN`, `SMOKE`, `FIRE`, `FALL` o `ASSAULT`) y Spring aplica su política.

Los modelos se conectan mediante adaptadores. Qwen puede producir un
`ContextDocument` (`documentType` + `payload`) y sirve para aportar contexto, pero
no crea una alerta por sí solo. Cambiar Qwen por otro modelo o cambiar el tipo de
documento no debe modificar el coordinador.

## Envío y seguimiento

Spring envía el trabajo a `POST /api/analysis-jobs` con `Content-Length` explícito
(máximo 64 KiB de JSON). Los identificadores son `yolo11m`, `roboflow` y
`qwen3-vl-2b-instruct`. Un HTTP 202 indica que Python aceptó la solicitud.

Python usa el token del trabajo para descargar el MP4 y enviar
`PUT /api/video-analysis/jobs/{jobId}/status` con `RUNNING` y después
`SUCCEEDED` (campo `result` como objeto JSON) o `FAILED` (campo `error`).
El resultado incluye los documentos de contexto. Si hay detección, Python
envía primero `POST /api/detection-events` con el token de la cámara,
`kind: INICIO` y `sequence: 1` (entero). El `eventId` vincula la alerta con el resultado.
