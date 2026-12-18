"""Human-in-the-loop.

Después de la síntesis, `risk_assessor` decide si la tarea es CRÍTICA. Criterios:

1. Efecto secundario: el pedido incluye publicar el informe (tool `publish_report`,
   que escribe fuera del sistema). Se activa con `publish: true` en el POST o si la
   pregunta pide publicar o enviar ("publicá", "enviá", ...).
2. Costo alto: el supervisor usó >= HIGH_COST_ITERATIONS iteraciones (cada una implica
   varias llamadas al LLM).
3. Baja confianza: la respuesta sale sin validación aprobada.

Si es crítica, `human_approval` llama a `interrupt()`: LangGraph guarda el checkpoint en
Redis y el grafo queda pausado hasta que POST /tasks/{id}/approve lo reanuda con
`Command(resume=...)`. Si no es crítica, se entrega directo.
"""

from __future__ import annotations

import json
import re
import time
from functools import lru_cache
from typing import Literal

import redis
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from app import settings

_PUBLISH_PATTERN = re.compile(r"\b(public[aá]|publicar|public[aá]lo|envi[aá]|enviar|mand[aá]|mandar)\b", re.I)


class ApprovalDecision(BaseModel):
    approved: bool = Field(description="True aprueba, False rechaza")
    reviewer: str = Field(default="anónimo", max_length=80)
    comment: str | None = Field(default=None, max_length=1000)


# --------------------------------------------------------------------------- #
# Herramienta con efectos secundarios (la acción que se protege con HITL)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _sync_redis() -> redis.Redis:
    return redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)


@tool
def publish_report(job_id: str, report: str, sources: list[str]) -> str:
    """Publica el informe final para los clientes (efecto secundario externo).
    En este prototipo lo escribe en la lista de Redis `reports:published`."""
    entry = {"job_id": job_id, "report": report, "sources": sources, "published_at": time.time()}
    _sync_redis().rpush(settings.PUBLISHED_REPORTS_KEY, json.dumps(entry, ensure_ascii=False))
    return f"Informe del job {job_id} publicado en {settings.PUBLISHED_REPORTS_KEY}"


# --------------------------------------------------------------------------- #
# Nodos
# --------------------------------------------------------------------------- #
def risk_assessor(state: dict) -> dict:
    reasons = []
    publish = state.get("publish_requested") or bool(_PUBLISH_PATTERN.search(state.get("question", "")))
    if publish:
        reasons.append("Efecto secundario: se va a publicar el informe para clientes (tool publish_report).")
    if state.get("iteration_count", 0) >= settings.HIGH_COST_ITERATIONS:
        reasons.append(f"Costo alto: {state['iteration_count']} iteraciones del supervisor "
                       f"(umbral {settings.HIGH_COST_ITERATIONS}).")
    if not (state.get("validation") or {}).get("approved"):
        reasons.append("Baja confianza: la respuesta no tiene una validación aprobada.")
    return {
        "publish_requested": publish,
        "requires_approval": bool(reasons),
        "risk_reasons": reasons,
        "contributions": [{"agent": "risk_assessor", "step": state.get("iteration_count", 0),
                           "task": "Evaluar si la tarea es crítica",
                           "summary": "CRÍTICA: " + " | ".join(reasons) if reasons else "no crítica",
                           "tools_used": []}],
    }


def route_after_risk(state: dict) -> Literal["human_approval", "deliver"]:
    return "human_approval" if state.get("requires_approval") else "deliver"


def human_approval(state: dict) -> dict:
    """Pausa obligatoria. El valor devuelto por interrupt() es lo que manda el humano."""
    decision = interrupt({
        "type": "approval_required",
        "reasons": state.get("risk_reasons", []),
        "action": "publish_report" if state.get("publish_requested") else "deliver_answer",
        "draft_answer": state.get("final_answer", ""),
        "sources": state.get("sources", []),
        "validation": state.get("validation", {}),
    })
    decision = ApprovalDecision.model_validate(decision)
    status = "APROBADO" if decision.approved else "RECHAZADO"
    return {
        "approval": decision.model_dump(),
        "contributions": [{"agent": "human_approval", "step": state.get("iteration_count", 0),
                           "task": "Aprobación humana", "summary": f"{status} por {decision.reviewer}",
                           "tools_used": []}],
        "messages": [AIMessage(content=f"Aprobación humana: {status}. {decision.comment or ''}", name="human")],
    }


def route_after_approval(state: dict) -> Literal["deliver", "rejected"]:
    return "deliver" if (state.get("approval") or {}).get("approved") else "rejected"


def deliver(state: dict) -> dict:
    """Entrega final. Si se pidió publicar, ejecuta la tool con efectos secundarios."""
    delivery = {"delivered": True, "published": False}
    tools_used = []
    if state.get("publish_requested"):
        job_id = state.get("job_id", "desconocido")
        delivery["publish_result"] = publish_report.invoke(
            {"job_id": job_id, "report": state.get("final_answer", ""), "sources": state.get("sources", [])}
        )
        delivery["published"] = True
        tools_used.append("publish_report")
    return {
        "delivery": delivery,
        "contributions": [{"agent": "deliver", "step": state.get("iteration_count", 0), "task": "Entrega",
                           "summary": "publicado" if delivery["published"] else "entregado", "tools_used": tools_used}],
    }


def rejected(state: dict) -> dict:
    comment = (state.get("approval") or {}).get("comment") or "sin comentario"
    return {
        "delivery": {"delivered": False, "published": False, "rejected_reason": comment},
        "contributions": [{"agent": "rejected", "step": state.get("iteration_count", 0), "task": "Cierre",
                           "summary": f"No se entrega: {comment}", "tools_used": []}],
    }
