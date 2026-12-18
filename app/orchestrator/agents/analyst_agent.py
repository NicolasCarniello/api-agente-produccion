"""Agente Analista: create_react_agent con herramientas de cómputo.

Recibe la instrucción del supervisor + los HALLAZGOS del investigador (no el
historial completo). Todo número que reporte tiene que salir de una herramienta.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.prebuilt import create_react_agent

from app.orchestrator.llm import get_llm, message_text
from app.orchestrator.state import OrchestratorState
from app.orchestrator.tools import get_analysis_tools

ANALYST_PROMPT = """[ROL:ANALISTA]
Sos el Agente de Análisis de un sistema multi-agente.
Trabajás EXCLUSIVAMENTE sobre los hallazgos que te pasa el investigador. No buscás
información nueva.

Herramientas:
- analyze_sentiment(texts): pasale las reseñas como lista, una por elemento.
- percent_change(old, new): variaciones porcentuales.
- calculator(expression): cualquier otra cuenta (por ej. cajas × precio).
- describe_numbers(values): estadística descriptiva.

Reglas:
1. TODO número de tu respuesta tiene que venir de una herramienta. No hagas cuentas de cabeza.
2. Si falta un dato para un cálculo, escribí "DATO FALTANTE: ..." en lugar de suponerlo.
3. Separá claramente RESULTADOS (números) de INTERPRETACIÓN (qué significan).
4. Si la instrucción incluye una REVISIÓN del validador, corregí exactamente eso.

Formato de salida: secciones "Sentimiento", "Métricas" e "Interpretación", y al final
la lista de herramientas usadas."""


@lru_cache(maxsize=1)
def build_analyst_agent():
    return create_react_agent(get_llm(), tools=get_analysis_tools(), prompt=ANALYST_PROMPT, name="analyst")


def analyst_node(state: OrchestratorState) -> dict:
    task = state.get("current_task") or "Analizá los hallazgos."
    step = state.get("iteration_count", 0)
    findings = state.get("research_findings", "")
    payload = (
        f"INSTRUCCIÓN DEL SUPERVISOR:\n{task}\n\n"
        f"PREGUNTA ORIGINAL DEL USUARIO:\n{state['question']}\n\n"
        f"HALLAZGOS DEL INVESTIGADOR:\n{findings}"
    )
    try:
        result = build_analyst_agent().invoke(
            {"messages": [HumanMessage(content=payload)]}, config={"recursion_limit": 25}
        )
    except Exception as e:
        return {
            "errors": [f"analyst (paso {step}): {type(e).__name__}: {e}"],
            "contributions": [{"agent": "analyst", "step": step, "task": task, "summary": "ERROR", "tools_used": []}],
        }

    msgs = result["messages"]
    analysis = message_text(msgs[-1])
    tools_used = [tc["name"] for m in msgs if isinstance(m, AIMessage) for tc in m.tool_calls]

    return {
        "analysis": analysis,
        "contributions": [{
            "agent": "analyst", "step": step, "task": task,
            "summary": f"{len(analysis)} caracteres, {len(tools_used)} llamadas a herramientas", "tools_used": tools_used,
        }],
        "messages": [AIMessage(content=f"Análisis listo ({len(tools_used)} cálculos con herramientas).", name="analyst")],
    }
