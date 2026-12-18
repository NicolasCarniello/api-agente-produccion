"""Nodo Validador: aplica una rúbrica a los outputs de los especialistas antes del END.

Dos capas:
1. Chequeos deterministas (baratos, sin LLM): hay fuentes, hay análisis, el analista
   usó herramientas.
2. Rúbrica con LLM y salida estructurada (ValidationVerdict).
Si rechaza, indica a QUÉ especialista devolver la tarea y con qué feedback.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.orchestrator import config
from app.orchestrator.llm import get_llm
from app.orchestrator.state import OrchestratorState, fresh_analysis

RUBRIC = """[ROL:VALIDADOR]
Sos el Validador de un sistema multi-agente. Evaluá el trabajo de los especialistas
con esta rúbrica (0-10 en total):

1. Cobertura (0-3): ¿hallazgos + análisis cubren TODAS las partes de la pregunta?
2. Respaldo (0-2): ¿cada dato de los hallazgos tiene fuente? ¿hay algo inventado?
3. Cálculos (0-3): ¿los números del análisis salen de herramientas y son consistentes
   con los datos de los hallazgos (mismas cifras de entrada)?
4. Coherencia (0-2): ¿el análisis contradice a los hallazgos o los interpreta de más?

Aprobá solo si el puntaje es >= {min_score} y no hay errores graves.
Si rechazás, elegí target_agent:
- "researcher" si faltan datos o fuentes,
- "analyst" si el problema está en los cálculos o la interpretación.
El feedback tiene que ser una instrucción concreta y accionable (qué corregir)."""


class ValidationVerdict(BaseModel):
    approved: bool = Field(description="True si cumple la rúbrica")
    score: int = Field(ge=0, le=10, description="Puntaje total de la rúbrica")
    issues: list[str] = Field(default_factory=list, description="Problemas encontrados")
    target_agent: Literal["researcher", "analyst", "none"] = Field(description="A quién devolver la tarea")
    feedback: str = Field(description="Instrucción concreta de corrección")


def _deterministic_checks(state: OrchestratorState) -> ValidationVerdict | None:
    if not state.get("research_findings") or not state.get("sources"):
        return ValidationVerdict(approved=False, score=0, issues=["No hay hallazgos con fuentes."],
                                 target_agent="researcher", feedback="Buscá datos en la base y citá las fuentes.")
    if not fresh_analysis(state):
        return ValidationVerdict(approved=False, score=0, issues=["No hay análisis."],
                                 target_agent="analyst", feedback="Analizá los hallazgos usando las herramientas.")
    analyst_runs = [c for c in state.get("contributions", []) if c["agent"] == "analyst" and c["summary"] != "ERROR"]
    if analyst_runs and not analyst_runs[-1]["tools_used"]:
        return ValidationVerdict(approved=False, score=2, issues=["El analista no usó herramientas: los números no son verificables."],
                                 target_agent="analyst", feedback="Recalculá todos los números con las herramientas.")
    return None


def validator_node(state: OrchestratorState) -> dict:
    step = state.get("iteration_count", 0)
    verdict = _deterministic_checks(state)
    via = "reglas"
    if verdict is None:
        via = "rúbrica LLM"
        prompt = [
            SystemMessage(content=RUBRIC.format(min_score=config.MIN_VALIDATION_SCORE)),
            HumanMessage(content=(
                f"PREGUNTA:\n{state['question']}\n\n"
                f"HALLAZGOS:\n{state['research_findings']}\n\n"
                f"ANÁLISIS:\n{fresh_analysis(state)}"
            )),
        ]
        try:
            verdict = get_llm().with_structured_output(ValidationVerdict).invoke(prompt)
        except Exception as e:
            return {"errors": [f"validator (paso {step}): {type(e).__name__}: {e}"],
                    "validation": {"approved": False, "score": 0, "issues": [str(e)], "target_agent": "none", "feedback": ""}}
        # El umbral lo impone el código, no solo el LLM.
        if verdict.approved and verdict.score < config.MIN_VALIDATION_SCORE:
            verdict.approved = False
            verdict.issues.append(f"Puntaje {verdict.score} menor al mínimo {config.MIN_VALIDATION_SCORE}.")
            if verdict.target_agent == "none":
                verdict.target_agent = "analyst"

    result = verdict.model_dump()
    status = "APROBADO" if verdict.approved else f"RECHAZADO → {verdict.target_agent}"
    if not state.get("sources"):
        evidence = "sin_evidencia"
    elif verdict.approved:
        evidence = "suficiente"
    else:
        evidence = "insuficiente"
    return {
        "validation": result,
        "evidence_status": evidence,
        "contributions": [{"agent": "validator", "step": step, "task": "Validar con rúbrica",
                           "summary": f"{status} (score {verdict.score}/10, vía {via})", "tools_used": []}],
        "messages": [AIMessage(content=f"Validación: {status}. {verdict.feedback}", name="validator")],
    }
