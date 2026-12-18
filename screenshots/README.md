# Evidencia de observabilidad (Arize Phoenix)

Corrida del 18/12/2026: 5 peticiones concurrentes contra la API (Gemini `gemini-3.5-flash-lite`, Redis 8, Phoenix 23) y un job con aprobación humana.

| Archivo | Qué muestra |
|---|---|
| `01-trazas.jpg` | Lista de trazas del proyecto: las 5 `job.start` de la carga (12:04), el job con HITL (`job.start` 12:31 + `job.resume` 12:35), con latencia, tokens y costo de cada ejecución |
| `02-traza-detalle.jpg` | Una ejecución abierta: árbol `job.start → supervisor → researcher → agent → tools…` con cada llamada a Gemini |
| `02b-llamada-gemini.jpg` | Span LLM del supervisor: modelo `gemini-3.5-flash-lite`, 386 tokens, 10,2 s, prompt y salida estructurada |
| `03-costo-y-tokens.jpg` | **Costo de la corrida de carga**: USD 0,01 prompt + 0,02 completion (34.684 + 7.006 tokens), costo por modelo. Total USD 0,0279 → **USD 0,0056 por ejecución** |
| `04-latencia-p95-y-costo.jpg` | **Latencia p95 de la corrida de carga = 146,79 s** (p50 137,6 s · max 148,65 s), 5 trazas OK, rango 12:00–12:10 |
| `05-hitl-sesion.jpg` | Sesión del job con HITL (session.id = job_id): turno 1 termina en `WAITING_APPROVAL` con el `approval_request` |
| `05b-hitl-aprobacion.jpg` | Turno 2: `approved: true, reviewer: nicolas` → `DONE` |
| `05c-hitl-publish-report.jpg` | Traza `job.resume`: `human_approval → deliver → publish_report` (tool con efecto secundario) |
| `06-load-test-terminal.txt` | Salida de `load_test.py`, `dashboard_report.py` y de los tests contra Redis 8 |
| `07-latencia-hora-con-hitl.jpg` | Percentiles del bucket de la hora completa (incluye el job con HITL; por eso su p95 es 185,8 s y no la de la carga) |

El costo lo calcula Phoenix con los tokens de entrada y salida y su tabla de precios (`gemini-3.5-flash-lite`: USD 0,30 / 1M input, USD 2,50 / 1M output). Es el precio de lista: con el free tier de Gemini la corrida no tuvo costo real.
