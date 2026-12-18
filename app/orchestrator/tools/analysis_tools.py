"""Herramientas del Agente Analista: sentimiento, cálculo seguro y estadística.

Son deterministas a propósito: el LLM decide QUÉ calcular, pero los números los
produce código verificable (no el modelo "de memoria").
"""

from __future__ import annotations

import ast
import operator
import re
import statistics
import unicodedata

from langchain_core.tools import tool

# --------------------------------------------------------------------------- #
# Sentimiento: léxico en español con manejo simple de negación e intensificadores
# --------------------------------------------------------------------------- #
_POS = {
    "excelente": 2, "increible": 2, "encanto": 2, "mejor": 2, "recomiendo": 1.5,
    "recomendable": 1.5, "buen": 1, "bueno": 1, "buena": 1, "rico": 1, "fresco": 1,
    "equilibrado": 1, "aromatico": 1, "ideal": 1, "sorpresa": 1, "correcto": 0.5,
    "aceptable": 0.5, "gusto": 1, "gran": 1,
}
_NEG = {
    "decepcionante": -2, "malo": -1.5, "mala": -1.5, "astringente": -1, "caro": -1,
    "tarde": -1, "danada": -1.5, "danado": -1.5, "falta": -1, "demasiado": -0.5,
    "dulce": -0.5, "especial": 0,
}
_NEGATORS = {"no", "nada", "nunca", "sin"}
_INTENSIFIERS = {"muy": 1.5, "super": 1.5, "poco": 0.5}


def _tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.findall(r"[a-z]+", text)


def score_text(text: str) -> float:
    toks = _tokens(text)
    score, n_hits = 0.0, 0
    for i, tok in enumerate(toks):
        val = _POS.get(tok, 0) + _NEG.get(tok, 0)
        if tok == "especial" and i > 0 and toks[i - 1] in _NEGATORS | {"nada"}:
            val = -0.5  # "nada especial"
        if val == 0:
            continue
        window = toks[max(0, i - 3):i]
        if any(w in _NEGATORS for w in window) and tok != "especial":
            val = -val
        if i > 0 and toks[i - 1] in _INTENSIFIERS:
            val *= _INTENSIFIERS[toks[i - 1]]
        score += val
        n_hits += 1
    if n_hits == 0:
        return 0.0
    return max(-1.0, min(1.0, score / (n_hits + 1)))


def _label(s: float) -> str:
    return "positivo" if s > 0.15 else "negativo" if s < -0.15 else "neutral"


@tool
def analyze_sentiment(texts: list[str]) -> dict:
    """Analiza el sentimiento de una lista de textos en español (por ejemplo, reseñas
    individuales). Devuelve el score de cada texto en [-1, 1], su etiqueta
    (positivo/neutral/negativo), el promedio y la distribución de etiquetas."""
    if not texts:
        return {"error": "La lista de textos está vacía."}
    items = [{"text": t[:80], "score": round(score_text(t), 3), "label": _label(score_text(t))} for t in texts]
    scores = [i["score"] for i in items]
    dist = {lbl: sum(1 for i in items if i["label"] == lbl) for lbl in ("positivo", "neutral", "negativo")}
    avg = round(statistics.mean(scores), 3)
    return {"items": items, "average_score": avg, "overall_label": _label(avg), "distribution": dist, "n": len(items)}


# --------------------------------------------------------------------------- #
# Calculadora segura (AST, sin eval)
# --------------------------------------------------------------------------- #
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"round", "abs"}:
        args = [_eval(a) for a in node.args]
        return {"round": round, "abs": abs}[node.func.id](*args)
    raise ValueError("Expresión no permitida")


@tool
def calculator(expression: str) -> str:
    """Evalúa una expresión aritmética de forma segura. Soporta + - * / ** %, paréntesis,
    round() y abs(). Ejemplo: '(14880 - 12400) / 12400 * 100'."""
    try:
        result = _eval(ast.parse(expression, mode="eval"))
        return f"{expression} = {round(result, 4)}"
    except (ValueError, SyntaxError, ZeroDivisionError) as e:
        return f"Error al calcular '{expression}': {e}"


@tool
def percent_change(old: float, new: float) -> dict:
    """Calcula la variación porcentual entre un valor anterior (old) y uno nuevo (new),
    además de la diferencia absoluta."""
    if old == 0:
        return {"error": "El valor anterior es 0; la variación porcentual no está definida."}
    return {"old": old, "new": new, "abs_change": round(new - old, 4), "pct_change": round((new - old) / old * 100, 2)}


@tool
def describe_numbers(values: list[float]) -> dict:
    """Estadística descriptiva de una lista de números: n, media, mediana, desvío,
    mínimo, máximo y suma."""
    if not values:
        return {"error": "Lista vacía"}
    return {
        "n": len(values), "mean": round(statistics.mean(values), 4),
        "median": statistics.median(values),
        "stdev": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
        "min": min(values), "max": max(values), "sum": round(sum(values), 4),
    }


def get_analysis_tools() -> list:
    return [analyze_sentiment, calculator, percent_change, describe_numbers]
