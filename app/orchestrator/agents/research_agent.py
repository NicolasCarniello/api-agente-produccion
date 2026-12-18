"""Agente Investigador: create_react_agent con herramientas de búsqueda acotadas.

Recibe SOLO la instrucción del supervisor + la pregunta original (no todo el
historial): evita la "contaminación de contexto".
"""

from __future__ import annotations

import re
from functools import lru_cache

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import create_react_agent

from app.orchestrator.llm import get_llm, message_text
from app.orchestrator.state import OrchestratorState
from app.orchestrator.tools import get_research_tools

RESEARCH_PROMPT = """[ROL:INVESTIGADOR]
Sos el Agente de Investigación de un sistema multi-agente.
Tu ÚNICO trabajo es encontrar información en las fuentes disponibles. No analizás,
no calculás, no opinás: eso lo hacen otros agentes.

Reglas:
1. Usá las herramientas (search_knowledge_base, get_document y, si existe, web_search).
   Hacé varias búsquedas cortas y específicas en lugar de una sola larga.
2. Copiá los datos relevantes de forma LITERAL (cifras, años, reseñas completas): el
   analista va a trabajar sobre tu texto y no tiene acceso a las fuentes.
3. Citá cada dato con su id y fuente, con el formato [doc-id] fuente=...
4. Si un dato no aparece en las fuentes, decilo explícitamente ("NO ENCONTRADO: ...").
   Nunca inventes información.
5. Si la instrucción incluye una REVISIÓN, corregí exactamente lo que se pide.

Formato de salida: una sección HALLAZGOS con los datos agrupados por tema y sus fuentes."""


@lru_cache(maxsize=1)
def build_research_agent():
    return create_react_agent(get_llm(), tools=get_research_tools(), prompt=RESEARCH_PROMPT, name="researcher")


def research_node(state: OrchestratorState) -> dict:
    task = state.get("current_task") or state["question"]
    payload = f"INSTRUCCIÓN DEL SUPERVISOR:\n{task}\n\nPREGUNTA ORIGINAL DEL USUARIO:\n{state['question']}"
    step = state.get("iteration_count", 0)
    try:
        result = build_research_agent().invoke(
            {"messages": [HumanMessage(content=payload)]}, config={"recursion_limit": 15}
        )
    except Exception as e:  # el error queda en el estado; el supervisor decide qué hacer
        return {
            "errors": [f"researcher (paso {step}): {type(e).__name__}: {e}"],
            "contributions": [{"agent": "researcher", "step": step, "task": task, "summary": "ERROR", "tools_used": []}],
        }

    msgs = result["messages"]
    findings = message_text(msgs[-1])
    tools_used = [tc["name"] for m in msgs if isinstance(m, AIMessage) for tc in m.tool_calls]
    retrieved: dict[str, dict] = {}
    for m in msgs:
        if isinstance(m, ToolMessage):
            for doc_id, score, src in re.findall(r"\[([\w\-]+)\] score=([\d.]+) fuente=(\S+)", message_text(m)):
                prev = retrieved.get(doc_id)
                if not prev or float(score) > prev["score"]:
                    retrieved[doc_id] = {"id": doc_id, "source": src, "score": float(score)}
    sources = sorted({s for m in msgs if isinstance(m, ToolMessage) for s in re.findall(r"fuente=(\S+)", message_text(m))})

    # Solo escribe SUS campos. Que el análisis/validación previos queden obsoletos
    # lo deduce el supervisor con fresh_analysis()/fresh_validation().
    return {
        "research_findings": findings,
        "retrieved_documents": sorted(retrieved.values(), key=lambda d: -d["score"]),
        "sources": sources,
        "contributions": [{
            "agent": "researcher", "step": step, "task": task,
            "summary": f"{len(findings)} caracteres, {len(sources)} fuentes", "tools_used": tools_used,
        }],
        "messages": [AIMessage(content=f"Investigación lista: {len(sources)} fuentes consultadas ({', '.join(sources)}).", name="researcher")],
    }
