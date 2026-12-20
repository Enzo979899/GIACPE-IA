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

## Estado actual

El backend ya expone `POST /api/detection-events` y la entrega de evidencias. La
API de creación/solicitud de `analysis-job` aún debe cerrarse en GIACPE; por eso
esta rama deja preparado el cliente y no inventa un endpoint de polling.

El coordinador conserva los documentos de contexto como `documentType` y
`payload` en memoria. Su endpoint de persistencia se cerrará junto con el
contrato de informes de Spring; mientras tanto no se mezclan con el evento de
alerta ni se guardan en Python.
