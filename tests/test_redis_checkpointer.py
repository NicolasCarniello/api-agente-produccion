"""Checkpointer en Redis (RedisSaver). Requiere Redis 8+ o Redis Stack (JSON + Query Engine).

Se saltea solo si el Redis disponible no tiene esos módulos (por ejemplo, Redis 7 de apt).
Con `docker compose up redis` corre completo:  TEST_REDIS_URL=redis://localhost:6379/0 pytest -q
"""

import uuid

import pytest
import redis

from app import settings


def _has_json_and_search(url: str) -> bool:
    try:
        r = redis.Redis.from_url(url)
        r.execute_command("JSON.SET", "__probe__", "$", "{}")
        r.delete("__probe__")
        r.execute_command("FT._LIST")
        return True
    except Exception:
        return False


@pytest.fixture
def redis_saver(redis_url, monkeypatch):
    if not _has_json_and_search(redis_url):
        pytest.skip("Este Redis no tiene JSON/Query Engine: usá Redis 8 (docker compose up redis)")
    monkeypatch.setattr(settings, "REDIS_URL", redis_url)
    monkeypatch.setattr(settings, "CHECKPOINTER", "redis")
    from app.graph import get_checkpointer

    get_checkpointer.cache_clear()
    yield get_checkpointer()
    get_checkpointer.cache_clear()


def test_interrupt_survives_restart(redis_saver, redis_url):
    """Pausa por HITL, se "reinicia" el proceso (grafo y saver nuevos) y se reanuda desde Redis."""
    from langgraph.checkpoint.redis import RedisSaver
    from langgraph.types import Command

    from app.graph import build_graph, production_initial_state

    job_id = uuid.uuid4().hex
    cfg = {"configurable": {"thread_id": job_id}, "recursion_limit": 60}
    g1 = build_graph(redis_saver)
    g1.invoke(production_initial_state(job_id, "Informe de ventas", publish=True), cfg)
    assert g1.get_state(cfg).interrupts, "debería quedar pausado esperando aprobación"

    fresh = RedisSaver(redis_url=redis_url)  # otro proceso / después de un reinicio
    fresh.setup()
    g2 = build_graph(fresh)
    state = g2.get_state(cfg)
    assert state.interrupts and state.values["question"] == "Informe de ventas"
    g2.invoke(Command(resume={"approved": True, "reviewer": "test"}), cfg)
    final = g2.get_state(cfg).values
    assert final["delivery"]["published"] is True
    assert len(list(g2.get_state_history(cfg))) > 5
