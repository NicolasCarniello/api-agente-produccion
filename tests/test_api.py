"""Tests de la API: ciclo de vida de jobs, HITL, FAILED, concurrencia y event loop libre.

Corren con Redis real (cola + estado de jobs) y el LLM mock.
"""

import asyncio
import time

import httpx
import pytest
import pytest_asyncio

from app import settings

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def client(redis_url, monkeypatch):
    monkeypatch.setattr(settings, "REDIS_URL", redis_url)
    monkeypatch.setattr(settings, "QUEUE_KEY", f"queue:test:{time.time_ns()}")
    import app.hitl as hitl

    hitl._sync_redis.cache_clear()
    from app.main import app

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


async def wait_status(client, job_id, statuses, timeout=20):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        job = (await client.get(f"/tasks/{job_id}")).json()
        if job["status"] in statuses:
            return job
        await asyncio.sleep(0.05)
    raise AssertionError(f"timeout esperando {statuses}; último estado {job['status']}")


async def test_post_returns_job_id_without_waiting(client):
    t0 = time.perf_counter()
    r = await client.post("/tasks", json={"question": "¿Cómo perciben los clientes el Malbec Reserva?"})
    assert r.status_code == 202 and r.json()["status"] == "PENDING"
    assert time.perf_counter() - t0 < 0.5
    job = await wait_status(client, r.json()["job_id"], {"DONE"})
    assert [h["status"] for h in job["history"]] == ["PENDING", "RUNNING", "DONE"]
    assert job["result"]["final_answer"] and job["result"]["delivery"]["delivered"]


async def test_hitl_approve_publishes(client, redis_url):
    import redis.asyncio as aioredis

    r = await client.post("/tasks", json={"question": "Informe de ventas", "publish": True})
    job_id = r.json()["job_id"]
    job = await wait_status(client, job_id, {"WAITING_APPROVAL"})
    assert job["approval_request"]["action"] == "publish_report"
    rd = aioredis.from_url(redis_url, decode_responses=True)
    before = await rd.llen(settings.PUBLISHED_REPORTS_KEY)
    assert (await client.post(f"/tasks/{job_id}/approve", json={"approved": True, "reviewer": "test"})).status_code == 202
    job = await wait_status(client, job_id, {"DONE"})
    assert job["result"]["delivery"]["published"] is True
    assert await rd.llen(settings.PUBLISHED_REPORTS_KEY) == before + 1
    # una segunda aprobación ya no corresponde
    assert (await client.post(f"/tasks/{job_id}/approve", json={"approved": True})).status_code == 409
    await rd.aclose()


async def test_hitl_reject_does_not_publish(client):
    job_id = (await client.post("/tasks", json={"question": "Publicá el informe de logística"})).json()["job_id"]
    await wait_status(client, job_id, {"WAITING_APPROVAL"})
    await client.post(f"/tasks/{job_id}/approve", json={"approved": False, "comment": "datos viejos"})
    job = await wait_status(client, job_id, {"REJECTED"})
    assert job["result"]["delivery"] == {"delivered": False, "published": False, "rejected_reason": "datos viejos"}


async def test_worker_exception_marks_failed(client, monkeypatch):
    import app.worker as worker

    def boom(*a, **k):
        raise RuntimeError("Gemini devolvió 429")

    monkeypatch.setattr(worker, "run_job", boom)
    job_id = (await client.post("/tasks", json={"question": "cualquier cosa"})).json()["job_id"]
    job = await wait_status(client, job_id, {"FAILED"})
    assert "429" in job["error"] and job["finished_at"]


async def test_event_loop_not_blocked_by_slow_jobs(client, monkeypatch):
    import app.worker as worker

    def slow(job_id, question, publish=False):
        time.sleep(1.5)  # simula llamadas al LLM bloqueantes
        return {"status": worker.JobStatus.DONE, "result": {"final_answer": "ok"}}

    monkeypatch.setattr(worker, "run_job", slow)
    ids = [(await client.post("/tasks", json={"question": f"pregunta {i}"})).json()["job_id"] for i in range(5)]
    await asyncio.sleep(0.2)  # los 5 ya están corriendo
    t0 = time.perf_counter()
    assert (await client.get("/health")).json()["redis"] is True
    assert time.perf_counter() - t0 < 0.3, "el event loop quedó bloqueado"
    for job_id in ids:
        await wait_status(client, job_id, {"DONE"})


async def test_five_concurrent_requests(client):
    ids = await asyncio.gather(*(client.post("/tasks", json={"question": f"¿Ventas del Malbec? #{i}"}) for i in range(5)))
    jobs = await asyncio.gather(*(wait_status(client, r.json()["job_id"], {"DONE"}) for r in ids))
    assert len({j["job_id"] for j in jobs}) == 5


async def test_unknown_job_404(client):
    assert (await client.get("/tasks/no-existe")).status_code == 404
    assert (await client.post("/tasks/no-existe/approve", json={"approved": True})).status_code == 404
