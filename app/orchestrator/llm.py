"""Factory del LLM.

- LLM_PROVIDER=anthropic (default) -> ChatAnthropic (Claude)
- LLM_PROVIDER=google             -> ChatGoogleGenerativeAI (Gemini, free tier)
- LLM_PROVIDER=openai             -> ChatOpenAI
- LLM_PROVIDER=mock               -> MockChatModel: modelo determinista y offline que
  imita las decisiones de cada rol. Sirve para testear el CABLEADO del grafo
  (ruteo, herramientas, estado, validación) sin gastar tokens ni necesitar API key.
  No reemplaza al LLM real: la demo "de verdad" se corre con anthropic/openai.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from app.orchestrator import config


def get_llm() -> BaseChatModel:
    provider = config.LLM_PROVIDER
    if provider == "mock":
        return MockChatModel()
    if provider in ("google", "gemini"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        # max_retries: el free tier tiene límite de requests por minuto (429 -> reintenta)
        return ChatGoogleGenerativeAI(model=config.GOOGLE_MODEL, temperature=config.TEMPERATURE, max_retries=6)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=config.OPENAI_MODEL, temperature=config.TEMPERATURE)
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=config.ANTHROPIC_MODEL, temperature=config.TEMPERATURE, max_tokens=2048)


def message_text(msg: BaseMessage) -> str:
    """Texto plano de un mensaje (Claude puede devolver una lista de bloques)."""
    content = msg.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)


# =========================================================================== #
# Mock determinista (solo para tests / demo offline)
# =========================================================================== #
def _tc(name: str, args: dict) -> dict:
    return {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}


def _blocks(text: str) -> dict[str, str]:
    """Separa el texto en bloques '[doc-id] ...' devueltos por search_knowledge_base."""
    parts = re.split(r"\n?\[([a-z0-9\-]+)\] score=", text)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}


class MockChatModel(BaseChatModel):
    bound_tools: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "mock-orchestrator"

    def bind_tools(self, tools, **kwargs):  # noqa: D401
        names = [getattr(t, "name", None) or getattr(t, "__name__", str(t)) for t in tools]
        return MockChatModel(bound_tools=names)

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda inp: self._structured(schema, inp))

    # ---------------- generación libre / con tools ---------------- #
    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        system = next((message_text(m) for m in messages if isinstance(m, SystemMessage)), "")
        human = next((message_text(m) for m in reversed(messages) if isinstance(m, HumanMessage)), "")
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]

        if "[ROL:INVESTIGADOR]" in system:
            msg = self._researcher(human, tool_msgs)
        elif "[ROL:ANALISTA]" in system:
            msg = self._analyst(human, tool_msgs)
        elif "[ROL:SINTETIZADOR]" in system:
            msg = AIMessage(content=self._synthesize(human))
        else:
            msg = AIMessage(content="(mock) sin rol reconocido")
        # Tokens aproximados (~4 caracteres por token) para que el modo mock también
        # muestre consumo en el dashboard de observabilidad.
        n_in = sum(len(message_text(m)) for m in messages) // 4
        n_out = max(1, (len(message_text(msg)) + len(str(msg.tool_calls))) // 4)
        msg.usage_metadata = {"input_tokens": n_in, "output_tokens": n_out, "total_tokens": n_in + n_out}
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _get_ls_params(self, stop=None, **kwargs):
        import os

        return {"ls_provider": "mock", "ls_model_type": "chat",
                "ls_model_name": os.getenv("MOCK_MODEL_NAME", "mock-orchestrator")}

    def _researcher(self, task: str, tool_msgs: list[ToolMessage]) -> AIMessage:
        if not tool_msgs:
            queries = ["ventas cajas 2024 2025 precio", "reseñas clientes opiniones"]
            if "logística" in task.lower() or "envío" in task.lower():
                queries.append("logística envíos costos")
            return AIMessage(content="", tool_calls=[_tc("search_knowledge_base", {"query": q, "k": 4}) for q in queries])
        seen, body = set(), []
        for tm in tool_msgs:
            for doc_id, block in _blocks("\n" + tm.content).items():
                if doc_id not in seen:
                    seen.add(doc_id)
                    body.append(f"[{doc_id}] score={block.strip()}")
        return AIMessage(content="HALLAZGOS (datos literales de la base):\n\n" + "\n\n".join(body))

    def _analyst(self, task: str, tool_msgs: list[ToolMessage]) -> AIMessage:
        blocks = _blocks("\n" + task)
        revision = "REVISIÓN" in task.upper()
        if not tool_msgs:
            calls = []
            for doc_id, block in blocks.items():
                if doc_id.startswith("resenas-"):
                    reviews = [r.strip() for r in re.split(r"Reseña \d+:", block)[1:]]
                    calls.append(_tc("analyze_sentiment", {"texts": reviews}))
            sales = self._sales(blocks)
            for prod, years in sales.items():
                if "2024" in years and "2025" in years:
                    calls.append(_tc("percent_change", {"old": years["2024"][0], "new": years["2025"][0]}))
                    if revision or not config.MOCK_FORCE_REVISION:
                        for y in ("2024", "2025"):
                            calls.append(_tc("calculator", {"expression": f"{years[y][0]} * {years[y][1]}"}))
            return AIMessage(content="", tool_calls=calls)

        sales = self._sales(blocks)
        products = [b.split("\n")[1].split(" - ")[-1] for d, b in blocks.items() if d.startswith("resenas-")]
        lines = ["ANÁLISIS (mock, calculado con herramientas):", "", "Sentimiento de reseñas:"]
        sent = [json.loads(tm.content) for tm in tool_msgs if tm.name == "analyze_sentiment"]
        for prod, s in zip(products, sent):
            lines.append(f"- {prod}: promedio {s['average_score']} ({s['overall_label']}), distribución {s['distribution']}")
        lines += ["", "Variación de ventas 2024→2025 (cajas):"]
        pcts = [json.loads(tm.content) for tm in tool_msgs if tm.name == "percent_change"]
        for prod, p in zip(sales, pcts):
            lines.append(f"- {prod}: {p['old']:.0f} → {p['new']:.0f} cajas ({p['pct_change']:+}%)")
        calcs = [tm.content for tm in tool_msgs if tm.name == "calculator"]
        if calcs:
            lines += ["", "Facturación estimada (cajas × precio promedio, USD):"]
            for i, prod in enumerate(sales):
                pair = calcs[2 * i: 2 * i + 2]
                if len(pair) == 2:
                    lines.append(f"- {prod}: 2024 {pair[0].split('= ')[-1]} | 2025 {pair[1].split('= ')[-1]}")
        lines += ["", "Herramientas usadas: " + ", ".join(sorted({tm.name for tm in tool_msgs}))]
        return AIMessage(content="\n".join(lines))

    @staticmethod
    def _sales(blocks: dict[str, str]) -> dict[str, dict[str, tuple[float, float]]]:
        out: dict[str, dict[str, tuple[float, float]]] = {}
        for doc_id, block in blocks.items():
            m = re.match(r"ventas-(\d{4})", doc_id)
            if not m:
                continue
            year = m.group(1)
            for prod, cajas in re.findall(r"([A-ZÁÉÍÓÚ][\wáéíóú ]+?): (\d+) cajas", block):
                price = re.search(rf"{re.escape(prod)} (\d+(?:\.\d+)?) USD", block)
                out.setdefault(prod.strip(), {})[year] = (float(cajas), float(price.group(1)) if price else 0.0)
        return out

    @staticmethod
    def _synthesize(prompt: str) -> str:
        analysis = prompt.split("ANÁLISIS DEL ANALISTA:")[-1].split("VALIDACIÓN:")[0].strip()
        return (
            "Respuesta final (mock):\n\n" + analysis +
            "\n\nConclusión: priorizar el producto con mejor sentimiento y mayor crecimiento; "
            "revisar el embalaje para bajar reclamos por envíos dañados."
        )

    # ---------------- salida estructurada ---------------- #
    def _structured(self, schema, inp: Any):
        msgs = inp if isinstance(inp, list) else getattr(inp, "to_messages", lambda: [inp])()
        text = "\n".join(message_text(m) if isinstance(m, BaseMessage) else str(m) for m in msgs)
        name = schema.__name__
        if name == "SupervisorDecision":
            def flag(key):
                m = re.search(rf"{key}: (\S+)", text)
                return m.group(1) if m else ""
            if flag("research_findings") == "NO":
                nxt, task = "researcher", "Buscá ventas 2024 y 2025, precios y reseñas de clientes de cada producto."
            elif flag("analysis") == "NO":
                nxt, task = "analyst", "Calculá sentimiento por producto y variación de ventas 2024→2025."
            elif flag("validation") == "PENDIENTE":
                nxt, task = "validator", "Validá hallazgos y análisis con la rúbrica."
            elif flag("validation") == "RECHAZADA":
                nxt = re.search(r"RECHAZADA → (\w+)", text).group(1)
                task = "Corregí lo que marcó el validador."
            else:
                nxt, task = "synthesizer", "Redactá la respuesta final."
            return schema(next_agent=nxt, task=task, reasoning=f"(mock) estado → {nxt}")
        if name == "ValidationVerdict":
            analysis = text.split("ANÁLISIS:")[-1]
            if "Facturación" not in analysis:
                return schema(approved=False, score=5, issues=["Falta estimar facturación (cajas × precio) para comparar productos."],
                              target_agent="analyst", feedback="Agregá la facturación estimada 2024 y 2025 por producto usando calculator.")
            return schema(approved=True, score=9, issues=[], target_agent="none", feedback="Cumple la rúbrica.")
        raise ValueError(f"Schema no soportado por el mock: {name}")
