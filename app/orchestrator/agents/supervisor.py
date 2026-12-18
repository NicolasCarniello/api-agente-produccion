"""Supervisor: router inteligente + controlador de flujo.

Decide con un LLM (salida estructurada con Literal) y aplica guardas deterministas
ANTES y DESPUÉS de la decisión del modelo:

Antes  -> límite de iteraciones, validación aprobada, revisiones agotadas.
Después -> criterio de suficiencia: no se puede sintetizar sin validación aprobada,
           no se puede analizar sin investigación, etc.

El supervisor coordina; nunca hace el trabajo de los especialistas.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.orchestrator import config
from app.orchestrator.llm import get_llm
from app.orchestrator.state import AgentName, OrchestratorState, fresh_analysis, fresh_validation

SUPERVISOR_PROMPT = """[ROL:SUPERVISOR]
Sos el Supervisor de un equipo de agentes. Dada la situación actual, decidí quién
debe intervenir ahora o si es momento de finalizar.

Equipo:
- researcher: busca datos en la base de conocimiento (y web si está disponible). No calcula.
- analyst: procesa los hallazgos con herramientas (sentimiento, porcentajes, cálculos).
- validator: revisa hallazgos + análisis con una rúbrica antes de responder.
- synthesizer: redacta la respuesta final para el usuario. Solo después de una validación aprobada.

Flujo esperado: researcher → analyst → validator → synthesizer.
Si el validador rechazó, mandá la tarea al agente que indicó (target_agent) con su feedback.

En "task" escribí una instrucción CORTA y ESPECÍFICA para el agente elegido: solo lo
que necesita saber, no repitas toda la conversación."""


class SupervisorDecision(BaseModel):
    next_agent: Literal["researcher", "analyst", "validator", "synthesizer"] = Field(description="Próximo nodo")
    task: str = Field(description="Instrucción acotada para ese agente")
    reasoning: str = Field(description="Justificación breve de la decisión")


def _status(state: OrchestratorState) -> str:
    val = fresh_validation(state)
    if not val:
        v = "PENDIENTE"
    elif val.get("approved"):
        v = f"APROBADA (score {val.get('score')})"
    else:
        v = f"RECHAZADA → {val.get('target_agent')} | feedback: {val.get('feedback')}"
    research, analysis = state.get("research_findings", ""), fresh_analysis(state)
    return "\n".join([
        f"PREGUNTA: {state['question']}",
        f"iteración: {state.get('iteration_count', 0)} de {config.MAX_ITERATIONS}",
        f"research_findings: {'SÍ' if research else 'NO'} ({len(research)} caracteres, {len(state.get('sources', []))} fuentes)",
        f"analysis: {'SÍ' if analysis else 'NO'} ({len(analysis)} caracteres)",
        f"validation: {v}",
        f"revisiones: {state.get('revision_count', {})} (máximo {config.MAX_REVISIONS} por agente)",
        f"errores: {state.get('errors', [])[-3:]}",
    ])


def _decision(next_agent: AgentName, task: str, reasoning: str, iteration: int, extra: dict | None = None) -> dict:
    update = {
        "next_agent": next_agent,
        "current_task": task,
        "supervisor_reasoning": reasoning,
        "iteration_count": iteration,
        "contributions": [{"agent": "supervisor", "step": iteration, "task": "routing",
                           "summary": f"→ {next_agent}: {reasoning}", "tools_used": []}],
        "messages": [AIMessage(content=f"Supervisor → {next_agent}. {reasoning}", name="supervisor")],
    }
    update.update(extra or {})
    return update


def supervisor_node(state: OrchestratorState) -> dict:
    it = state.get("iteration_count", 0) + 1
    # Solo cuentan los outputs vigentes (no obsoletos por un trabajo posterior)
    val = fresh_validation(state)
    revs = state.get("revision_count") or {}
    research, analysis = state.get("research_findings"), fresh_analysis(state)

    # ---------- Guardas previas (deterministas) ----------
    if it > config.MAX_ITERATIONS:
        return _decision("synthesizer", "Respondé con lo disponible y aclarás las limitaciones.",
                         f"Límite de {config.MAX_ITERATIONS} iteraciones alcanzado (parada forzada).", it)
    if val.get("approved"):
        return _decision("synthesizer", "Redactá la respuesta final.", "Validación aprobada: criterio de suficiencia cumplido.", it)
    # Errores técnicos repetidos (API caída, sin red, cuota): no tiene sentido seguir reintentando.
    for agent in ("researcher", "analyst"):
        fails = sum(1 for c in state.get("contributions", []) if c["agent"] == agent and c["summary"] == "ERROR")
        if fails >= config.MAX_REVISIONS:
            return _decision("synthesizer", "Informá el error técnico al usuario.",
                             f"{agent} falló {fails} veces por errores técnicos: se corta.", it)
    target = val.get("target_agent")
    if val and target in ("researcher", "analyst") and revs.get(target, 0) >= config.MAX_REVISIONS:
        return _decision("synthesizer", "Respondé con lo disponible y explicitá las observaciones del validador.",
                         f"{target} ya usó sus {config.MAX_REVISIONS} revisiones: se cierra con advertencia.", it)

    # ---------- Decisión del LLM ----------
    try:
        d = get_llm().with_structured_output(SupervisorDecision).invoke(
            [SystemMessage(content=SUPERVISOR_PROMPT), HumanMessage(content=_status(state))]
        )
        nxt, task, reasoning = d.next_agent, d.task, d.reasoning
    except Exception as e:  # si el LLM falla, se sigue el flujo por defecto
        nxt, task, reasoning = "validator", "Validá el trabajo disponible.", f"Fallback por error del LLM: {e}"

    # ---------- Guardas posteriores (criterio de suficiencia) ----------
    overrides = []
    if nxt in ("analyst", "validator", "synthesizer") and not research:
        nxt, task = "researcher", task if nxt == "researcher" else f"Buscá los datos necesarios para: {state['question']}"
        overrides.append("sin investigación todavía → researcher")
    elif nxt in ("validator", "synthesizer") and not analysis:
        nxt, task = "analyst", "Analizá los hallazgos con las herramientas."
        overrides.append("sin análisis todavía → analyst")
    elif nxt == "synthesizer" and not val.get("approved"):
        nxt, task = "validator", "Validá hallazgos y análisis con la rúbrica."
        overrides.append("no se sintetiza sin validación aprobada")
    # Validación rechazada: no tiene sentido re-validar lo mismo; vuelve al especialista señalado.
    if nxt in ("validator", "synthesizer") and val and not val.get("approved") and target in ("researcher", "analyst"):
        nxt = target
        overrides.append(f"el validador rechazó → refinamiento de {target}")
    if overrides:
        reasoning = f"{reasoning} [override: {'; '.join(overrides)}]"

    # ---------- Ciclo de refinamiento ----------
    extra = {}
    if val and not val.get("approved") and nxt == target:
        task = f"REVISIÓN solicitada por el validador: {val.get('feedback')}\nProblemas: {val.get('issues')}\n{task}"
        if nxt == "analyst" and analysis:
            task += f"\n\nTU ANÁLISIS ANTERIOR (corregilo):\n{analysis}"
        extra["revision_count"] = {nxt: revs.get(nxt, 0) + 1}

    return _decision(nxt, task, reasoning, it, extra)


def route_from_supervisor(state: OrchestratorState) -> Literal["researcher", "analyst", "validator", "synthesizer"]:
    """Arista condicional: mapea la decisión del supervisor al nombre del nodo."""
    return state["next_agent"]
