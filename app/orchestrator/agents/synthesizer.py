"""Nodo Sintetizador: fase final que integra los aportes en una respuesta para el usuario."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.orchestrator.llm import get_llm, message_text
from app.orchestrator.state import OrchestratorState, fresh_analysis, fresh_validation

SYNTH_PROMPT = """[ROL:SINTETIZADOR]
Redactá la respuesta final para el usuario integrando los hallazgos y el análisis.
- Respondé directamente la pregunta, en español rioplatense claro.
- Usá SOLO datos de los hallazgos y números del análisis. No agregues cifras nuevas.
- Cerrá con una recomendación y la lista de fuentes.
- Si la validación no fue aprobada, avisá al usuario qué limitaciones tiene la respuesta."""


def _abstain(state: OrchestratorState) -> dict:
    errors = state.get("errors", [])
    if errors:
        answer = (
            "No pude completar la investigación por un error técnico (no por falta de datos), "
            "así que no respondo sin evidencia.\n"
            f"Último error: {errors[-1][:300]}\n"
            "Revisá la API key, la conexión o la cuota del proveedor del LLM y volvé a intentar."
        )
    else:
        answer = (
            "No puedo responder esta pregunta con respaldo: las fuentes consultadas no tienen "
            "evidencia suficiente sobre el tema, y prefiero no inventar datos.\n"
            f"Pregunta: {state['question']}\n"
            "Sugerencia: reformulá la pregunta o sumá documentos a la base de conocimiento."
        )
    step = state.get("iteration_count", 0)
    return {
        "final_answer": answer,
        "task_completed": True,
        "contributions": [{"agent": "synthesizer", "step": step, "task": "Abstención",
                           "summary": "ABSTENCIÓN por falta de evidencia", "tools_used": []}],
        "messages": [AIMessage(content=answer, name="synthesizer")],
    }


def synthesizer_node(state: OrchestratorState) -> dict:
    # Abstención: sin fuentes no hay respuesta, aunque el LLM "sepa" algo de memoria.
    if not state.get("sources") or state.get("evidence_status") == "sin_evidencia":
        return _abstain(state)
    val = fresh_validation(state)
    prompt = (
        f"PREGUNTA:\n{state['question']}\n\n"
        f"HALLAZGOS DEL INVESTIGADOR:\n{state.get('research_findings', '')}\n\n"
        f"ANÁLISIS DEL ANALISTA:\n{fresh_analysis(state)}\n\n"
        f"VALIDACIÓN:\n{val}\n\n"
        f"FUENTES: {state.get('sources', [])}"
    )
    try:
        answer = message_text(get_llm().invoke([SystemMessage(content=SYNTH_PROMPT), HumanMessage(content=prompt)]))
    except Exception as e:
        answer = f"No pude generar la síntesis ({e}). Análisis disponible:\n{state.get('analysis', '')}"
    if not val.get("approved"):
        answer += "\n\n⚠️ Respuesta sin validación aprobada: " + "; ".join(val.get("issues", []) or ["límite de iteraciones"])
    if state.get("sources") and "kb://" not in answer:
        answer += "\n\nFuentes: " + ", ".join(state["sources"])
    step = state.get("iteration_count", 0)
    return {
        "final_answer": answer,
        "task_completed": True,
        "contributions": [{"agent": "synthesizer", "step": step, "task": "Respuesta final",
                           "summary": f"{len(answer)} caracteres", "tools_used": []}],
        "messages": [AIMessage(content=answer, name="synthesizer")],
    }
