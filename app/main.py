"""API REST asíncrona del orquestador multi-agente.

POST /tasks                  -> encola y devuelve job_id (202, no espera al grafo)
GET  /tasks/{job_id}         -> estado del job (PENDING/RUNNING/WAITING_APPROVAL/DONE/REJECTED/FAILED)
POST /tasks/{job_id}/approve -> aprobación humana: reanuda el grafo pausado
GET  /health                 -> Redis + observabilidad + workers

Todos los endpoints son `async` y solo hablan con Redis por el cliente asyncio:
ninguna llamada al LLM ni al grafo ocurre dentro de un request.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from app import settings
from app.hitl import ApprovalDecision
from app.jobs import JobStatus, JobStore
from app.observability import init_observability, mode
from app.orchestrator import config as orch_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")


class TaskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000, examples=["¿Qué producto conviene priorizar el año que viene?"])
    publish: bool = Field(default=False, description="Publicar el informe al final (acción crítica: requiere aprobación)")


class TaskAccepted(BaseModel):
    job_id: str
    status: JobStatus
    status_url: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_observability()
    store = JobStore()
    await store.ping()
    app.state.store = store
    app.state.stop = asyncio.Event()
    app.state.workers = []
    if settings.RUN_WORKER_IN_API:
        from app.worker import run_workers

        app.state.workers = await run_workers(store, settings.WORKER_CONCURRENCY, app.state.stop)
    yield
    app.state.stop.set()
    await asyncio.gather(*app.state.workers, return_exceptions=True)
    await store.close()


app = FastAPI(title="Orquestador multi-agente · API de producción", version="1.0.0", lifespan=lifespan)


@app.post("/tasks", response_model=TaskAccepted, status_code=status.HTTP_202_ACCEPTED)
async def create_task(req: TaskRequest) -> TaskAccepted:
    store: JobStore = app.state.store
    job_id = await store.create(req.model_dump())
    await store.enqueue({"job_id": job_id, "action": "start", "request": req.model_dump()})
    return TaskAccepted(job_id=job_id, status=JobStatus.PENDING, status_url=f"/tasks/{job_id}")


@app.get("/tasks/{job_id}")
async def get_task(job_id: str) -> dict:
    job = await app.state.store.get(job_id)
    if job is None:
        raise HTTPException(404, f"No existe el job {job_id}")
    return job


@app.post("/tasks/{job_id}/approve", status_code=status.HTTP_202_ACCEPTED)
async def approve_task(job_id: str, decision: ApprovalDecision) -> dict:
    store: JobStore = app.state.store
    job = await store.get(job_id)
    if job is None:
        raise HTTPException(404, f"No existe el job {job_id}")
    if job["status"] != JobStatus.WAITING_APPROVAL.value:
        raise HTTPException(409, f"El job está en {job['status']}, no espera aprobación")
    await store.update(job_id, JobStatus.PENDING, approval=decision.model_dump())
    await store.enqueue({"job_id": job_id, "action": "resume", "decision": decision.model_dump()})
    return {"job_id": job_id, "status": JobStatus.PENDING, "approved": decision.approved}


@app.get("/health")
async def health() -> dict:
    try:
        redis_ok = await app.state.store.ping()
    except Exception:
        redis_ok = False
    alive = sum(1 for t in app.state.workers if not t.done())
    return {"status": "ok" if redis_ok else "degraded", "redis": redis_ok, "observability": mode(),
            "llm_provider": orch_config.LLM_PROVIDER, "workers_alive": alive,
            "checkpointer": settings.CHECKPOINTER}
