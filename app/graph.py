"""Orquestador multi-agente del Módulo 6 + HITL + checkpointer en Redis.

Grafo:
START → supervisor ⇄ {researcher, analyst, validator} → synthesizer → risk_assessor
      → (no crítica) deliver → END
      → (crítica)    human_approval ⏸ interrupt → deliver | rejected → END
"""

from __future__ import annotations

import logging
from functools import lru_cache

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app import settings
from app.hitl import deliver, human_approval, rejected, risk_assessor, route_after_approval, route_after_risk
from app.orchestrator.agents import (
    analyst_node,
    research_node,
    route_from_supervisor,
    supervisor_node,
    synthesizer_node,
    validator_node,
)
from app.orchestrator.state import OrchestratorState, initial_state

log = logging.getLogger("graph")


class ProductionState(OrchestratorState):
    job_id: str
    publish_requested: bool
    requires_approval: bool
    risk_reasons: list[str]
    approval: dict
    delivery: dict


def production_initial_state(job_id: str, question: str, publish: bool = False) -> dict:
    return initial_state(question) | {
        "job_id": job_id, "publish_requested": publish, "requires_approval": False,
        "risk_reasons": [], "approval": {}, "delivery": {},
    }


@lru_cache(maxsize=1)
def get_checkpointer() -> BaseCheckpointSaver:
    """RedisSaver en producción (requiere Redis 8+ o Redis Stack: JSON + Query Engine)."""
    if settings.CHECKPOINTER == "memory":
        from langgraph.checkpoint.memory import InMemorySaver

        log.warning("CHECKPOINTER=memory: el estado NO persiste (solo para tests)")
        return InMemorySaver()
    from langgraph.checkpoint.redis import RedisSaver

    ttl = {"default_ttl": settings.CHECKPOINT_TTL_MINUTES, "refresh_on_read": True} if settings.CHECKPOINT_TTL_MINUTES else None
    saver = RedisSaver(redis_url=settings.REDIS_URL, ttl=ttl)
    saver.setup()  # crea los índices la primera vez (idempotente)
    return saver


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    b = StateGraph(ProductionState)
    b.add_node("supervisor", supervisor_node)
    b.add_node("researcher", research_node)
    b.add_node("analyst", analyst_node)
    b.add_node("validator", validator_node)
    b.add_node("synthesizer", synthesizer_node)
    b.add_node("risk_assessor", risk_assessor)
    b.add_node("human_approval", human_approval)
    b.add_node("deliver", deliver)
    b.add_node("rejected", rejected)

    b.add_edge(START, "supervisor")
    b.add_conditional_edges("supervisor", route_from_supervisor,
                            {"researcher": "researcher", "analyst": "analyst",
                             "validator": "validator", "synthesizer": "synthesizer"})
    for worker in ("researcher", "analyst", "validator"):
        b.add_edge(worker, "supervisor")
    b.add_edge("synthesizer", "risk_assessor")
    b.add_conditional_edges("risk_assessor", route_after_risk, {"human_approval": "human_approval", "deliver": "deliver"})
    b.add_conditional_edges("human_approval", route_after_approval, {"deliver": "deliver", "rejected": "rejected"})
    b.add_edge("deliver", END)
    b.add_edge("rejected", END)
    return b.compile(checkpointer=checkpointer if checkpointer is not None else get_checkpointer())


@lru_cache(maxsize=1)
def get_graph():
    return build_graph()
