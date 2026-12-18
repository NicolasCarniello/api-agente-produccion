"""Observabilidad: Arize Phoenix (OpenInference/OpenTelemetry) o LangSmith.

- Phoenix: `register()` + el instrumentador de LangChain de OpenInference
  (solo ese: sin instrumentar FastAPI, ver init_observability). Cada nodo de LangGraph, cada llamada al LLM (con tokens de entrada y
  salida, de donde Phoenix calcula el costo) y cada tool quedan como spans.
- LangSmith: alcanza con LANGSMITH_TRACING=true + LANGSMITH_API_KEY; LangChain/LangGraph
  envían las trazas solos.

`traced()` decora funciones propias (la ejecución de un job, la tool con efectos
secundarios) para que aparezcan como span raíz con el job_id, y `job_context()` agrupa
todas las trazas de un job bajo la misma sesión (session.id = job_id). Esto importa en
HITL: antes y después de la aprobación hay dos ejecuciones, pero una sola sesión.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
from typing import Any, Callable

from app import settings

log = logging.getLogger("observability")
_MODE = "none"
_tracer = None


def init_observability() -> str:
    """Se llama una vez al arrancar la API o el worker. Devuelve el modo activo."""
    global _MODE, _tracer
    mode = settings.OBSERVABILITY
    if mode == "phoenix":
        try:
            from phoenix.otel import register

            from openinference.instrumentation.langchain import LangChainInstrumentor

            provider = register(
                project_name=settings.PHOENIX_PROJECT_NAME,
                endpoint=settings.PHOENIX_COLLECTOR_ENDPOINT,
                # Ni auto_instrument ni provider global: FastAPI trae telemetría nativa que
                # usa el provider global, y cada GET de polling sería una "traza" de
                # milisegundos que distorsiona la latencia p95 del dashboard.
                auto_instrument=False,
                set_global_tracer_provider=False,
                batch=True,
                verbose=False,
            )
            LangChainInstrumentor().instrument(tracer_provider=provider)  # nodos, LLM (tokens) y tools
            _tracer = provider.get_tracer("api-agente")
            _MODE = "phoenix"
        except Exception as e:  # la API no se cae si falta el colector
            log.warning("Phoenix no disponible (%s): sigo sin trazas", e)
            _MODE = "none"
    elif mode == "langsmith":
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        if not os.getenv("LANGSMITH_API_KEY"):
            log.warning("OBSERVABILITY=langsmith pero falta LANGSMITH_API_KEY")
        _MODE = "langsmith"
    else:
        _MODE = "none"
    log.info("Observabilidad: %s", _MODE)
    return _MODE


def mode() -> str:
    return _MODE


def _short(value: Any, limit: int = 4000) -> str:
    try:
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        text = str(value)
    return text[:limit]


def traced(name: str, kind: str = "CHAIN") -> Callable:
    """Decorador de trazas. kind: CHAIN | TOOL | AGENT (convención OpenInference)."""

    def deco(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if _MODE == "phoenix" and _tracer is not None:
                with _tracer.start_as_current_span(name) as span:
                    span.set_attribute("openinference.span.kind", kind)
                    span.set_attribute("input.value", _short({"args": args[1:] if args else [], "kwargs": kwargs}))
                    try:
                        out = fn(*args, **kwargs)
                    except Exception as e:
                        span.record_exception(e)
                        from opentelemetry.trace import Status, StatusCode

                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        raise
                    span.set_attribute("output.value", _short(out))
                    return out
            if _MODE == "langsmith":
                from langsmith import traceable

                return traceable(name=name, run_type="tool" if kind == "TOOL" else "chain")(fn)(*args, **kwargs)
            return fn(*args, **kwargs)

        return wrapper

    return deco


@contextlib.contextmanager
def job_context(job_id: str, phase: str):
    """Agrupa las trazas del job: session.id = job_id (+ metadata con la fase)."""
    if _MODE == "phoenix":
        from openinference.instrumentation import using_metadata, using_session

        with using_session(job_id), using_metadata({"job_id": job_id, "phase": phase}):
            yield
    else:
        yield


def langchain_run_config(job_id: str, phase: str) -> dict:
    """Metadata/tags que LangChain propaga a LangSmith (y Phoenix registra como metadata)."""
    return {"metadata": {"job_id": job_id, "phase": phase, "session_id": job_id},
            "tags": [f"job:{job_id}", phase], "run_name": f"job-{phase}"}
