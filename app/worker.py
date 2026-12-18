"""Worker: consume la cola de Redis y ejecuta el grafo en segundo plano.

- El grafo (LangGraph + LLM + RedisSaver) es síncrono: se ejecuta con
  `asyncio.to_thread`, así el event loop de FastAPI nunca se bloquea.
- Cualquier excepción deja el job en FAILED con el error, para que el cliente que hace
  polling no quede esperando para siempre.
- Corre dentro de la API (RUN_WORKER_IN_API=true, default) o como proceso aparte:
  `python -m app.worker` (escala horizontal: varios workers leyendo la misma cola).
"""

from __future__ import annotations

import asyncio
import logging
import traceback
from typing import Any

from langgraph.types import Command

from app import settings
from app.graph import get_graph, production_initial_state
from app.jobs import JobStatus, JobStore
from app.observability import init_observability, job_context, langchain_run_config, traced

log = logging.getLogger("worker")


# --------------------------------------------------------------------------- #
# Ejecución síncrona del grafo (corre en un thread)
# --------------------------------------------------------------------------- #
def _config(job_id: str, phase: str) -> dict:
    return {"configurable": {"thread_id": job_id}, "recursion_limit": settings.GRAPH_RECURSION_LIMIT,
            **langchain_run_config(job_id, phase)}


def _outcome(graph, config: dict) -> dict[str, Any]:
    """Lee el checkpoint y decide: pausado por HITL, rechazado o terminado."""
    snapshot = graph.get_state(config)
    values = snapshot.values
    summary = {
        "final_answer": values.get("final_answer", ""),
        "sources": values.get("sources", []),
        "evidence_status": values.get("evidence_status"),
        "validation": values.get("validation", {}),
        "iterations": values.get("iteration_count", 0),
        "revision_count": values.get("revision_count", {}),
        "risk_reasons": values.get("risk_reasons", []),
        "approval": values.get("approval", {}),
        "delivery": values.get("delivery", {}),
        "trace": [f"[{c['step']}] {c['agent']}: {c['summary']}" for c in values.get("contributions", [])],
        "errors": values.get("errors", []),
    }
    if snapshot.interrupts:
        return {"status": JobStatus.WAITING_APPROVAL, "approval_request": snapshot.interrupts[0].value, "result": summary}
    if (values.get("approval") or {}).get("approved") is False:
        return {"status": JobStatus.REJECTED, "result": summary}
    return {"status": JobStatus.DONE, "result": summary}


@traced("job.start", kind="AGENT")
def run_job(job_id: str, question: str, publish: bool = False) -> dict[str, Any]:
    graph, config = get_graph(), _config(job_id, "start")
    with job_context(job_id, "start"):
        graph.invoke(production_initial_state(job_id, question, publish), config)
    return _outcome(graph, config)


@traced("job.resume", kind="AGENT")
def resume_job(job_id: str, decision: dict[str, Any]) -> dict[str, Any]:
    graph, config = get_graph(), _config(job_id, "resume")
    if not graph.get_state(config).interrupts:
        raise RuntimeError(f"El job {job_id} no está pausado esperando aprobación")
    with job_context(job_id, "resume"):
        graph.invoke(Command(resume=decision), config)
    return _outcome(graph, config)


# --------------------------------------------------------------------------- #
# Loop asíncrono
# --------------------------------------------------------------------------- #
async def process_message(store: JobStore, msg: dict[str, Any]) -> None:
    job_id = msg["job_id"]
    try:
        await store.update(job_id, JobStatus.RUNNING)
        if msg["action"] == "start":
            req = msg["request"]
            out = await asyncio.to_thread(run_job, job_id, req["question"], req.get("publish", False))
        elif msg["action"] == "resume":
            out = await asyncio.to_thread(resume_job, job_id, msg["decision"])
        else:
            raise ValueError(f"Acción desconocida: {msg['action']}")
        await store.update(job_id, out.pop("status"), **out)
    except Exception as e:  # nunca dejar un job colgado en RUNNING
        log.exception("Job %s falló", job_id)
        await store.update(job_id, JobStatus.FAILED, error=f"{type(e).__name__}: {e}",
                           error_trace="".join(traceback.format_exception(e))[-3000:])


async def worker_loop(store: JobStore, worker_id: int, stop: asyncio.Event) -> None:
    log.info("worker %s escuchando %s", worker_id, settings.QUEUE_KEY)
    while not stop.is_set():
        try:
            msg = await store.dequeue(timeout=1)
        except Exception:
            log.exception("Error leyendo la cola; reintento en 2s")
            await asyncio.sleep(2)
            continue
        if msg:
            await process_message(store, msg)


async def run_workers(store: JobStore, n: int, stop: asyncio.Event) -> list[asyncio.Task]:
    # Compila el grafo y prepara el checkpointer antes de aceptar trabajo
    await asyncio.to_thread(get_graph)
    return [asyncio.create_task(worker_loop(store, i, stop)) for i in range(n)]


async def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    init_observability()
    store, stop = JobStore(), asyncio.Event()
    tasks = await run_workers(store, settings.WORKER_CONCURRENCY, stop)
    try:
        await asyncio.gather(*tasks)
    finally:
        stop.set()
        await store.close()


if __name__ == "__main__":
    asyncio.run(_main())
