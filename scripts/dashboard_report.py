"""Lectura del dashboard de Phoenix después de la prueba de carga.

    python scripts/dashboard_report.py                     # últimas trazas del proyecto
    python scripts/dashboard_report.py --last 5            # solo las 5 trazas más recientes

Responde las preguntas de la consigna con los datos de Phoenix:
- costo total y por ejecución, y latencia p50/p95 (calculados por Phoenix)
- en qué nodo del grafo se concentra la latencia
- qué nodo consume más tokens
Complementa a las capturas, no las reemplaza.
"""

from __future__ import annotations

import argparse
import os

import httpx
import pandas as pd

NODES = {"supervisor", "researcher", "analyst", "validator", "synthesizer",
         "risk_assessor", "human_approval", "deliver", "rejected"}


def gql(base: str, query: str, variables: dict | None = None) -> dict:
    headers = {"Authorization": f"Bearer {os.environ['PHOENIX_API_KEY']}"} if os.getenv("PHOENIX_API_KEY") else {}
    r = httpx.post(f"{base}/graphql", json={"query": query, "variables": variables or {}}, headers=headers, timeout=30)
    r.raise_for_status()
    body = r.json()
    if body.get("errors"):
        raise RuntimeError(f"GraphQL de Phoenix: {body['errors']}")
    return body["data"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.getenv("PHOENIX_BASE_URL", "http://localhost:6006"))
    ap.add_argument("--project", default=os.getenv("PHOENIX_PROJECT_NAME", "orquestador-multiagente"))
    ap.add_argument("--last", type=int, default=0, help="analizar solo las N trazas más recientes")
    args = ap.parse_args()

    from phoenix.client import Client

    df = Client(base_url=args.base_url).spans.get_spans_dataframe(project_identifier=args.project, limit=100_000)
    if df.empty:
        raise SystemExit("No hay spans en el proyecto. ¿Corriste la prueba de carga con OBSERVABILITY=phoenix?")
    df["duration_s"] = (df["end_time"] - df["start_time"]).dt.total_seconds()
    roots = df[df["parent_id"].isna()].sort_values("start_time")
    if args.last:
        roots = roots.tail(args.last)
        df = df[df["context.trace_id"].isin(roots["context.trace_id"])]

    # Nodo del grafo al que pertenece cada span (ancestro más cercano con nombre de nodo)
    parent = dict(zip(df.index, df["parent_id"]))
    name = dict(zip(df.index, df["name"]))

    def node_of(span_id):
        seen = 0
        while span_id is not None and isinstance(span_id, str) and seen < 200:
            if name.get(span_id) in NODES:
                return name[span_id]
            span_id, seen = parent.get(span_id), seen + 1
        return "(fuera de nodo)"

    llm = df[df["span_kind"] == "LLM"].copy()
    llm["node"] = [node_of(i) for i in llm.index]
    tok_cols = {"attributes.llm.token_count.prompt": "tokens_in", "attributes.llm.token_count.completion": "tokens_out",
                "attributes.llm.token_count.total": "tokens_total"}
    llm = llm.rename(columns={k: v for k, v in tok_cols.items() if k in llm.columns})
    for c in tok_cols.values():
        if c not in llm.columns:
            llm[c] = 0

    # Solo nodos de primer nivel: create_react_agent(name="analyst") genera un span
    # interno con el mismo nombre que el nodo y lo contaría dos veces.
    is_node = df["name"].isin(NODES)
    top_level = [node_of(parent.get(i)) == "(fuera de nodo)" for i in df.index]
    node_spans = df[is_node & pd.Series(top_level, index=df.index)]
    by_node = node_spans.groupby("name")["duration_s"].agg(["count", "sum", "mean"]).rename(
        columns={"count": "ejecuciones", "sum": "latencia_total_s", "mean": "latencia_media_s"})
    tokens = llm.groupby("node")[["tokens_in", "tokens_out", "tokens_total"]].sum()
    calls = llm.groupby("node").size().rename("llamadas_llm")
    table = by_node.join(calls, how="outer").join(tokens, how="outer").fillna(0)
    table["%_latencia"] = (100 * table["latencia_total_s"] / table["latencia_total_s"].sum()).round(1)
    table["%_tokens"] = (100 * table["tokens_total"] / max(1, table["tokens_total"].sum())).round(1)
    table = table.sort_values("latencia_total_s", ascending=False).round(3)

    lat = roots["end_time"].sub(roots["start_time"]).dt.total_seconds()
    q = gql(args.base_url, """query { projects { edges { node { name traceCount
        costSummary { total { cost tokens } }
        p50: latencyMsQuantile(probability: 0.5) p95: latencyMsQuantile(probability: 0.95) } } } }""")
    proj = next((e["node"] for e in q["projects"]["edges"] if e["node"]["name"] == args.project), {})
    cost = (proj.get("costSummary") or {}).get("total", {}).get("cost")

    print(f"\n=== Proyecto {args.project} · {len(roots)} trazas analizadas ===")
    print(f"Latencia por traza (calculada de los spans): p50={lat.median():.2f}s  "
          f"p95={lat.quantile(0.95, interpolation='higher'):.2f}s  max={lat.max():.2f}s")
    if proj:
        print(f"Phoenix (todo el proyecto, {proj['traceCount']} trazas): p50={proj['p50'] / 1000 if proj['p50'] else 0:.2f}s  "
              f"p95={proj['p95'] / 1000 if proj['p95'] else 0:.2f}s  costo total=USD {cost if cost is not None else 'sin precio'}")
        if cost is not None and proj["traceCount"]:
            print(f"Costo por ejecución (promedio): USD {cost / proj['traceCount']:.6f}")
    print("\nPor nodo del grafo:")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(table.to_string())
    top_lat = table["latencia_total_s"].idxmax()
    top_tok = table["tokens_total"].idxmax() if table["tokens_total"].sum() else "-"
    print(f"\n→ La latencia se concentra en: {top_lat} ({table.loc[top_lat, '%_latencia']}%)")
    if top_tok != "-":
        print(f"→ El nodo que más tokens consume: {top_tok} ({table.loc[top_tok, '%_tokens']}%)")


if __name__ == "__main__":
    main()
