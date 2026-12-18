"""Herramientas del Agente Investigador.

- `search_knowledge_base`: búsqueda BM25 sobre una base local (simula la Vector DB
  de pre-entregas anteriores, sin depender de embeddings ni de API keys).
- `get_document`: trae un documento completo por id.
- `web_search` (opcional): Tavily, solo si hay TAVILY_API_KEY.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache

from langchain_core.tools import tool

from app.orchestrator import config

_STOPWORDS = set(
    "el la los las un una unos unas de del y o a en con por para que se su sus es al lo "
    "como mas más pero muy le les ya este esta estos estas fue son ser entre sobre cual "
    "cuál cómo qué hay sin me mi".split()
)


def _normalize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    tokens = re.findall(r"[a-z0-9]+", text)
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


@lru_cache(maxsize=1)
def _load_kb() -> list[dict]:
    with open(config.KB_PATH, encoding="utf-8") as f:
        return json.load(f)


def bm25_search(query: str, k: int = 3) -> list[tuple[float, dict]]:
    """BM25 clásico (k1=1.5, b=0.75) sobre título + tags + contenido."""
    docs = _load_kb()
    corpus = [_normalize(f"{d['title']} {' '.join(d['tags'])} {d['content']}") for d in docs]
    avgdl = sum(len(d) for d in corpus) / len(corpus)
    n = len(corpus)
    df = Counter(term for doc in corpus for term in set(doc))
    q_terms = _normalize(query)

    scored = []
    for doc, tokens in zip(docs, corpus):
        tf = Counter(tokens)
        score = 0.0
        for term in q_terms:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            num = tf[term] * 2.5
            den = tf[term] + 1.5 * (1 - 0.75 + 0.75 * len(tokens) / avgdl)
            score += idf * num / den
        if score > 0:
            scored.append((round(score, 3), doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]


@tool
def search_knowledge_base(query: str, k: int = 3) -> str:
    """Busca en la base de conocimiento interna (reportes de ventas, reseñas de clientes,
    contexto de mercado y logística). Devuelve los k documentos más relevantes con su
    fuente. Usá consultas cortas y específicas, por ejemplo 'ventas 2025 malbec' o
    'reseñas cabernet'."""
    results = bm25_search(query, k=k)
    if not results:
        return "Sin resultados para esa consulta. Probá con otras palabras clave."
    blocks = [
        f"[{doc['id']}] score={score} fuente={doc['source']}\n{doc['title']}\n{doc['content']}"
        for score, doc in results
    ]
    return "\n\n".join(blocks)


@tool
def get_document(doc_id: str) -> str:
    """Devuelve el contenido completo de un documento de la base por su id
    (por ejemplo 'ventas-2024')."""
    for doc in _load_kb():
        if doc["id"] == doc_id:
            return f"fuente={doc['source']}\n{doc['title']}\n{doc['content']}"
    ids = ", ".join(d["id"] for d in _load_kb())
    return f"No existe el documento '{doc_id}'. Ids disponibles: {ids}"


def get_research_tools() -> list:
    tools = [search_knowledge_base, get_document]
    if config.TAVILY_API_KEY:
        try:
            from langchain_tavily import TavilySearch

            tools.append(TavilySearch(max_results=3, name="web_search"))
        except ImportError:
            pass
    return tools
