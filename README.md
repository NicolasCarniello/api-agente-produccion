# API de producción para el orquestador multi-agente

Pre-entrega 7: el orquestador multi-agente del Módulo 6 (supervisor, investigador, analista, validador y sintetizador en LangGraph) expuesto como una **API REST asíncrona con FastAPI**. Suma lo siguiente:

- **Endpoints que no bloquean:** `POST /tasks` encola y devuelve un `job_id` al instante.
- **Redis:** guarda el estado de los jobs, la cola de trabajo y los **checkpoints de LangGraph** (`RedisSaver`).
- **Observabilidad con Arize Phoenix** (OpenInference): una traza por ejecución, con cada nodo, llamada al LLM (tokens y costo) y tool.
- **Human-in-the-loop:** el grafo se **pausa con `interrupt()`** en las tareas críticas hasta que alguien aprueba o rechaza.
- **Prueba de carga** con 5 peticiones concurrentes y un script que lee costo, p95 y consumo por nodo desde Phoenix.

---

## Arquitectura

```mermaid
flowchart LR
    C[Cliente] -- "POST /tasks" --> API[FastAPI async]
    API -- "job:{id} = PENDING<br/>RPUSH queue:jobs" --> R[(Redis 8)]
    API -- "202 + job_id" --> C
    W[Worker async<br/>N coroutines] -- "BLPOP queue:jobs" --> R
    W -- "asyncio.to_thread(grafo)" --> G[LangGraph<br/>orquestador M6 + HITL]
    G -- "checkpoints (RedisSaver)" --> R
    G -- "trazas OTLP" --> P[Arize Phoenix]
    W -- "RUNNING / WAITING_APPROVAL /<br/>DONE / REJECTED / FAILED" --> R
    C -- "GET /tasks/{id} (polling)" --> API
    C -- "POST /tasks/{id}/approve" --> API
```

### El grafo (orquestador del M6 + HITL)

```mermaid
graph TD;
	__start__([__start__]):::first
	__start__ --> supervisor;
	supervisor -.-> researcher;
	supervisor -.-> analyst;
	supervisor -.-> validator;
	supervisor -.-> synthesizer;
	researcher --> supervisor;
	analyst --> supervisor;
	validator --> supervisor;
	synthesizer --> risk_assessor;
	risk_assessor -.->|no crítica| deliver;
	risk_assessor -.->|crítica| human_approval;
	human_approval -.->|aprobado| deliver;
	human_approval -.->|rechazado| rejected;
	deliver --> __end__([__end__]):::last;
	rejected --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

> Generado con `build_graph().get_graph().draw_mermaid()`. La parte supervisor ⇄ especialistas es la misma del Módulo 6, portada en `app/orchestrator/`.

## Estructura

```
app/
├── main.py           # FastAPI: POST /tasks · GET /tasks/{id} · POST /tasks/{id}/approve · GET /health
├── graph.py          # orquestador M6 + nodos HITL + checkpointer RedisSaver
├── worker.py         # consume la cola, corre el grafo en un thread y actualiza el estado (FAILED ante excepciones)
├── jobs.py           # estado de jobs y cola en Redis (cliente asyncio)
├── observability.py  # Phoenix (OpenInference) o LangSmith + decorador @traced + sesión por job
├── hitl.py           # evaluación de riesgo, interrupt(), tool con efectos secundarios (publish_report)
├── settings.py       # configuración por variables de entorno
└── orchestrator/     # el sistema multi-agente del Módulo 6 (agentes, tools, estado, LLM)
scripts/
├── load_test.py         # 5 peticiones concurrentes + p50/p95 del lado cliente
└── dashboard_report.py  # lee Phoenix: costo por ejecución, p95, latencia y tokens por nodo
tests/                   # API, HITL, FAILED, event loop y RedisSaver (persistencia entre reinicios)
screenshots/             # capturas del dashboard (ver screenshots/README.md)
docker-compose.yml       # redis:8 + phoenix + api
```

---

## Endpoints

| Método | Ruta | Qué hace | Respuesta |
|---|---|---|---|
| `POST` | `/tasks` | Crea el job en Redis, lo encola y vuelve **sin esperar al grafo**. Body: `{"question": "...", "publish": false}` | `202 {job_id, status: PENDING, status_url}` |
| `GET` | `/tasks/{job_id}` | Estado, historial de transiciones, resultado o error | `200` / `404` |
| `POST` | `/tasks/{job_id}/approve` | Aprobación humana. Body: `{"approved": true, "reviewer": "...", "comment": "..."}` | `202` / `404` / `409` si no espera aprobación |
| `GET` | `/health` | Redis, modo de observabilidad, workers vivos, proveedor LLM | `200` |

Documentación interactiva en `http://localhost:8000/docs`.

### Estados del job

```
PENDING → RUNNING → DONE
                  → WAITING_APPROVAL → (approve) PENDING → RUNNING → DONE
                                     → (reject)  PENDING → RUNNING → REJECTED
                  → FAILED   (cualquier excepción en segundo plano)
```

Cada transición queda en `history` con su timestamp. Si el worker falla, el job pasa a `FAILED` con `error` y `error_trace`, así el cliente que hace polling no queda esperando para siempre.

## Cómo evita bloquear el event loop

- Los endpoints son `async` y **solo** hablan con Redis por el cliente `redis.asyncio`. Ningún request llama al LLM ni al grafo.
- El grafo (LLM, tools y `RedisSaver`, todo síncrono) corre en el worker con `asyncio.to_thread`. El test `test_event_loop_not_blocked_by_slow_jobs` tiene 5 jobs bloqueantes corriendo a la vez y comprueba que `/health` responda en menos de 300 ms.
- Patrón **worker con cola en Redis** (`RPUSH`/`BLPOP`). Por defecto corre dentro del proceso de la API (`WORKER_CONCURRENCY` coroutines). Con `RUN_WORKER_IN_API=false` y `python -m app.worker` corre como proceso separado y se pueden levantar varios leyendo la misma cola.

## Persistencia en Redis

| Clave | Tipo | Contenido |
|---|---|---|
| `job:{id}` | hash (TTL 7 días) | status, request, history, result, approval_request, approval, error, timestamps, duración |
| `queue:jobs` | lista | mensajes `{"job_id", "action": "start" \| "resume"}` |
| `checkpoint:*`, `checkpoint_write:*` | JSON + índices | **checkpoints de LangGraph** (`RedisSaver`), uno por paso, con `thread_id = job_id` |
| `reports:published` | lista | efecto secundario de la tool `publish_report` (solo tras aprobación) |

El `thread_id` del grafo es el `job_id`. Por eso un job pausado por HITL **sobrevive a un reinicio de la API**: al aprobarlo, el worker reanuda desde el checkpoint guardado en Redis. Esto lo prueba `tests/test_redis_checkpointer.py`, que pausa el grafo, crea un `RedisSaver` nuevo (como otro proceso) y lo reanuda.

> `RedisSaver` necesita Redis con **JSON y Query Engine**: Redis 8 o posterior (o Redis Stack). El Redis 7 que trae `apt` en Ubuntu **no sirve**; usá `docker compose`.

## Human-in-the-loop

Después de la síntesis, `risk_assessor` decide si la tarea es **crítica**:

| Criterio | Se activa cuando |
|---|---|
| **Efecto secundario** | se pide publicar el informe (`"publish": true`, o la pregunta dice "publicá", "enviá", "mandá"...). La tool `publish_report` escribe fuera del sistema |
| **Costo alto** | el supervisor usó `≥ HIGH_COST_ITERATIONS` iteraciones (cada una implica varias llamadas al LLM) |
| **Baja confianza** | la respuesta no tiene una validación aprobada |

Si es crítica, `human_approval` llama a `interrupt()` con el borrador, las razones y la acción pendiente. El checkpoint queda en Redis y el job en `WAITING_APPROVAL` (el payload se ve en `approval_request`). `POST /tasks/{id}/approve` encola un `resume`, y el worker reanuda con `Command(resume=decisión)`: si se aprueba, `deliver` ejecuta la tool; si se rechaza, `rejected` cierra sin efectos secundarios.

## Observabilidad (Arize Phoenix)

- `observability.py` registra el tracer de Phoenix e instrumenta **LangChain/LangGraph** con OpenInference. Cada nodo, cada llamada al LLM (con `llm.model_name` y tokens de entrada y salida) y cada tool es un span. **Phoenix calcula el costo solo** con su tabla de precios (incluye `gemini-3.5-flash-lite`).
- `@traced("job.start")` y `@traced("job.resume")` crean el span raíz de cada ejecución: **una traza = una ejecución**.
- `job_context()` pone `session.id = job_id`, así las dos trazas de un job con HITL (antes y después de aprobar) quedan agrupadas en la misma sesión.
- **No se instrumenta FastAPI:** el tracer de Phoenix no se registra como global. FastAPI trae telemetría nativa, y cada `GET /tasks/{id}` del polling aparecería como una traza de milisegundos que **distorsiona la p95**. Lo detecté en pruebas y lo corregí.
- Alternativa: `OBSERVABILITY=langsmith` + `LANGSMITH_API_KEY` (LangChain envía las trazas solo).

---

## Cómo levantarlo

### Opción A: todo con Docker Compose (recomendada)

```bash
cp .env.example .env          # completá GOOGLE_API_KEY (o el proveedor que uses)
docker compose up -d --build  # redis:8 + phoenix + api
curl localhost:8000/health
```

- API: http://localhost:8000/docs
- Phoenix: http://localhost:6006

### Opción B: Redis y Phoenix en Docker, API local (más cómoda para desarrollar)

```bash
docker compose up -d redis phoenix
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # REDIS_URL=redis://localhost:6379/0 (default)
uvicorn app.main:app --port 8000
```

### Probarlo a mano

```bash
# 1) Tarea normal
curl -s -XPOST localhost:8000/tasks -H 'content-type: application/json' \
  -d '{"question":"¿Cómo perciben los clientes el Malbec Reserva y cuánto crecieron sus ventas?"}'
curl -s localhost:8000/tasks/<job_id>

# 2) Tarea crítica (HITL): queda en WAITING_APPROVAL
curl -s -XPOST localhost:8000/tasks -H 'content-type: application/json' \
  -d '{"question":"Armá el informe de ventas de los tres vinos","publish":true}'
curl -s localhost:8000/tasks/<job_id>          # status: WAITING_APPROVAL + approval_request
curl -s -XPOST localhost:8000/tasks/<job_id>/approve -H 'content-type: application/json' \
  -d '{"approved":true,"reviewer":"nicolas","comment":"ok"}'
curl -s localhost:8000/tasks/<job_id>          # status: DONE, delivery.published = true
docker compose exec redis redis-cli LRANGE reports:published 0 -1
```

## Prueba de carga: 5 peticiones concurrentes

```bash
python scripts/load_test.py --auto-approve      # 5 jobs a la vez contra http://localhost:8000
python scripts/dashboard_report.py --last 5     # costo, p95 y consumo por nodo según Phoenix
```

- `load_test.py` lanza las 5 peticiones con `asyncio.gather`, mide cuánto tarda cada `POST` en responder (milisegundos, porque solo encola) y la latencia de punta a punta de cada job. Calcula p50/p95 del lado cliente y guarda todo en `load_test_results/`. `--auto-approve` aprueba los jobs que el sistema marque como críticos para que ninguno quede esperando.
- `dashboard_report.py` le pregunta a Phoenix el **costo total y por ejecución**, la **latencia p50/p95** y arma una tabla por nodo del grafo con **latencia y tokens**, para responder dónde se concentra la latencia y qué nodo consume más.

**Capturas** (en `screenshots/`, detalle en `screenshots/README.md`):

1. Phoenix → proyecto `orquestador-multiagente` → **Traces**: las 5 trazas `job.start` de la corrida.
2. Una traza abierta con el árbol de nodos, las llamadas al LLM y las tools.
3. **Costo por ejecución**: columna de costo de cada traza y el costo total del dashboard del proyecto.
4. **Latencia p95**: pestaña de dashboard/métricas del proyecto (percentiles de latencia de trazas).
5. Un job con HITL: `job.start` + `job.resume` en la misma sesión.

> **Gemini free tier:** cada job hace unas 12 a 20 llamadas al LLM, y 5 en paralelo pueden chocar contra el límite por minuto (429). El cliente reintenta solo. Si aun así hay jobs `FAILED`, bajá `WORKER_CONCURRENCY=2`: las 5 peticiones siguen siendo concurrentes contra la API y el worker las procesa de a 2.

## Tests

```bash
pytest -q                                              # usa un redis-server local si existe, LLM mock
TEST_REDIS_URL=redis://localhost:6379/0 pytest -q      # contra el Redis 8 de docker compose (incluye RedisSaver)
```

| Test | Qué verifica |
|---|---|
| `test_post_returns_job_id_without_waiting` | `POST` responde 202 en menos de 0,5 s; el job pasa PENDING → RUNNING → DONE |
| `test_hitl_approve_publishes` | pausa en `WAITING_APPROVAL`; al aprobar ejecuta la tool con efectos secundarios; una segunda aprobación da 409 |
| `test_hitl_reject_does_not_publish` | al rechazar termina en `REJECTED` sin publicar |
| `test_worker_exception_marks_failed` | una excepción en segundo plano deja el job en `FAILED` con el error |
| `test_event_loop_not_blocked_by_slow_jobs` | con 5 jobs bloqueantes corriendo, `/health` responde en menos de 300 ms |
| `test_five_concurrent_requests` | 5 peticiones concurrentes terminan todas |
| `test_interrupt_survives_restart` | **RedisSaver:** pausa, "reinicio" (saver nuevo) y reanudación desde Redis |

## Resultados de la corrida de carga

Corrida del 18/12/2026 con Gemini `gemini-3.5-flash-lite` (free tier), Redis 8 y Phoenix 23, `WORKER_CONCURRENCY=5`. Evidencia en [`screenshots/`](screenshots/).

| Métrica | Valor | Fuente |
|---|---|---|
| Peticiones concurrentes | 5 → **5 DONE**, 0 FAILED | `load_test.py` |
| Respuesta del `POST /tasks` (máx.) | **20 ms**: la API encola y no espera al grafo | `load_test.py` |
| Latencia p50 / **p95** / máx. por ejecución | 137,6 s / **146,8 s** / 148,7 s | Phoenix (`04-latencia-p95-y-costo.jpg`) |
| Costo total de la corrida | USD 0,0279 (34.684 tokens de entrada + 7.006 de salida) | Phoenix (`03-costo-y-tokens.jpg`) |
| **Costo por ejecución** | **USD 0,0056** | Phoenix / `dashboard_report.py` |
| Nodo con más latencia | supervisor (39,7%) | `dashboard_report.py` |
| Nodo con más tokens | analyst (31,8%) | `dashboard_report.py` |
| Checkpointer en Redis 8 (incluye reanudar tras reinicio) | 8/8 tests OK | `pytest` en el contenedor |
| HITL | pausa en `WAITING_APPROVAL`, aprobación, `publish_report` ejecutado | `05*-hitl-*.jpg` |

### Lectura del dashboard

| Nodo | Llamadas al LLM | Latencia total | % latencia | Tokens | % tokens |
|---|---|---|---|---|---|
| supervisor | 15 | 238,4 s | 39,7% | 5.713 | 13,7% |
| analyst | 10 | 156,1 s | 26,0% | 13.267 | 31,8% |
| validator | 5 | 91,0 s | 15,1% | 5.208 | 12,5% |
| researcher | 12 | 82,9 s | 13,8% | 11.341 | 27,2% |
| synthesizer | 5 | 32,7 s | 5,4% | 6.161 | 14,8% |
| risk_assessor, deliver | 0 | < 0,01 s | 0% | 0 | 0% |

- **La latencia no la explican los tokens.** El supervisor consume solo el 13,7% de los tokens pero se lleva el 39,7% de la latencia: unos 16 s por llamada al LLM. En la traza (`02b-llamada-gemini.jpg`) una decisión de 386 tokens tardó 10,2 s. La hipótesis más consistente es la espera por el límite de requests por minuto del free tier de Gemini: con 5 jobs en paralelo, las llamadas cortas y frecuentes del supervisor (decide en cada iteración) son las que más esperan. Con un plan pago o con `WORKER_CONCURRENCY` más bajo, la latencia por llamada debería bajar sin tocar el código.
- **El costo sí lo explican los tokens.** El analista (31,8%) y el investigador (27,2%) concentran el consumo porque reciben los hallazgos completos (reseñas y reportes literales). El 83% del consumo son tokens de entrada, y la salida aporta el 63% del costo por su precio más alto. Para bajarlo, el investigador podría devolver un resumen estructurado en lugar del texto literal.
- **El orquestador no agrega latencia propia:** `risk_assessor` y `deliver` tardan milisegundos. Todo el tiempo está en las llamadas al LLM.
- **La API no se degrada con carga:** con los 5 jobs corriendo, cada `POST` respondió en 20 ms o menos, porque el trabajo pesado corre en el worker.
