"""Esquema de estado compartido del orquestador.

Ideas clave:
- Hereda de MessagesState: `messages` es la conversación "pública" (pregunta del
  usuario, resúmenes cortos de cada agente y respuesta final).
- Cada especialista escribe SOLO sus propios campos (research_*, analysis_*, ...).
- `contributions` es un log append-only (reducer operator.add) que permite rastrear
  qué agente aportó qué, en qué paso y con qué herramientas.
- `iteration_count` + `revision_count` son las guardas contra bucles infinitos.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langgraph.graph import MessagesState

# Nombres de nodo a los que el supervisor puede rutear. Se reutiliza en el grafo.
AgentName = Literal["researcher", "analyst", "validator", "synthesizer"]
SpecialistName = Literal["researcher", "analyst"]


class Contribution(TypedDict):
    """Un aporte trazable de un agente al estado compartido."""

    agent: str              # quién
    step: int               # en qué iteración del supervisor
    task: str               # qué instrucción recibió
    summary: str            # qué devolvió (resumen corto)
    tools_used: list[str]   # con qué herramientas


class ValidationResult(TypedDict, total=False):
    approved: bool
    score: int                                  # 0-10 según la rúbrica
    issues: list[str]
    target_agent: Literal["researcher", "analyst", "none"]
    feedback: str


def merge_dicts(left: dict, right: dict) -> dict:
    """Reducer para contadores por agente: combina en vez de pisar."""
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class OrchestratorState(MessagesState):
    # --- Entrada ---
    question: str

    # --- Control de flujo (lo escribe el supervisor) ---
    next_agent: AgentName
    current_task: str                 # instrucción ACOTADA para el próximo especialista
    supervisor_reasoning: str
    iteration_count: int
    revision_count: Annotated[dict[str, int], merge_dicts]
    task_completed: bool

    # --- Salidas de especialistas (cada uno escribe solo las suyas) ---
    research_findings: str                 # texto con datos literales + citas
    retrieved_documents: list[dict]        # [{id, source, score}] devueltos por las tools
    sources: list[str]
    analysis: str
    validation: ValidationResult
    evidence_status: Literal["pendiente", "suficiente", "insuficiente", "sin_evidencia"]

    # --- Salida final ---
    final_answer: str

    # --- Trazabilidad ---
    contributions: Annotated[list[Contribution], operator.add]
    errors: Annotated[list[str], operator.add]


# --------------------------------------------------------------------------- #
# Frescura: en vez de que un nodo borre los campos de otro (violaría "cada nodo
# escribe solo lo suyo"), se deduce del log `contributions` qué quedó obsoleto.
# --------------------------------------------------------------------------- #
def last_step(state: dict, agent: str) -> int:
    steps = [c["step"] for c in state.get("contributions", []) if c["agent"] == agent and c["summary"] != "ERROR"]
    return max(steps) if steps else -1


def fresh_analysis(state: dict) -> str:
    """El análisis vale solo si se hizo DESPUÉS de la última investigación."""
    if last_step(state, "analyst") < last_step(state, "researcher"):
        return ""
    return state.get("analysis", "")


def fresh_validation(state: dict) -> dict:
    """La validación vale solo si es posterior al último trabajo de ambos especialistas."""
    if last_step(state, "validator") < max(last_step(state, "researcher"), last_step(state, "analyst")):
        return {}
    return state.get("validation") or {}


def initial_state(question: str) -> dict:
    """Estado inicial explícito: evita KeyError y deja claro el contrato."""
    from langchain_core.messages import HumanMessage

    return {
        "messages": [HumanMessage(content=question, name="user")],
        "question": question,
        "current_task": "",
        "supervisor_reasoning": "",
        "iteration_count": 0,
        "revision_count": {"researcher": 0, "analyst": 0},
        "task_completed": False,
        "research_findings": "",
        "retrieved_documents": [],
        "sources": [],
        "analysis": "",
        "validation": {},
        "evidence_status": "pendiente",
        "final_answer": "",
        "contributions": [],
        "errors": [],
    }
