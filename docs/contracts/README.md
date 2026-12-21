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

Para varias cámaras, `SPRING_CAMERA_TOKENS_JSON` proporciona un mapa JSON de
UUID de cámara a token, configurado como secreto. Si se configura el mapa, cada
cámara del trabajo debe estar incluida. Para una sola cámara se mantiene
`SPRING_CAMERA_TOKEN`. El resultado del trabajo conserva `videoSecond` para
cada evento; `detectedAt` indica el momento de envío, no la fecha de grabación.
Los errores temporales al enviar eventos se reintentan hasta tres veces con el
mismo `eventId`. Antes del primer envío, el lote completo se registra en SQLite;
al reiniciar el servidor HTTP se reintentan los eventos pendientes en orden y
con sus identificadores originales. Spring confirma el trabajo con el token de
la cámara después de aceptar todos los eventos. La cola solo conserva entregas
pendientes, incluidas sus capturas; no guarda el vídeo ni los tokens.

El servidor registra cada trabajo antes de responder HTTP 202. Tras un reinicio,
Spring emite un token nuevo para el trabajo y la cámara autorizados, sin guardar
el token de vídeo en la cola. Si ya existe un lote de eventos, se entrega ese
lote sin volver a ejecutar los modelos. El bloqueo local de la cola impide dos
workers sobre el mismo volumen; el MVP debe desplegarse con una única instancia.

En Docker, el volumen `giacpe_ia_pending` debe conservarse entre reinicios. Fuera
de Docker, `GIACPE_PENDING_DB` debe apuntar a un directorio persistente protegido;
por defecto se usa `.giacpe-state/pending.sqlite3`. No se deben borrar ni compartir
los archivos de la cola mientras haya entregas pendientes.
El endpoint de finalización correspondiente debe estar desplegado en Spring antes
de activar este worker. La asociación de evidencias requiere indicar su observación
(tipo, instante y caja). Las que no puedan asociarse se conservan en Spring,
vinculadas al trabajo y a la cámara, con su modelo y observación si están disponibles.
Un `GLOBAL_ADMIN` o `MANAGER` puede consultar su lista y descargar su contenido en
`/api/video-analysis/jobs/{jobId}/unassociated-evidence`. No se asignan a un evento
sin una relación inequívoca; la operación de asociación posterior aún no está implementada.
Spring autoriza la finalización recuperada con el token de la cámara y comprueba
que el trabajo pertenece a esa cámara y está en curso. Una repetición con el
mismo resultado es idempotente. Las capturas y clips pendientes pueden permanecer
temporalmente en la cola hasta que Spring confirme su entrega.
