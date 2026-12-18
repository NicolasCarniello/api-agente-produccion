"""Prueba de carga: N peticiones concurrentes contra la API (default 5).

    python scripts/load_test.py                    # 5 preguntas no críticas
    python scripts/load_test.py --auto-approve     # si alguna queda en WAITING_APPROVAL, la aprueba
    python scripts/load_test.py --base-url http://localhost:8000 -n 5

Mide la latencia de punta a punta de cada job (POST → estado terminal), calcula p50/p95
del lado del cliente y guarda todo en load_test_results/<timestamp>.json. El costo por
ejecución y la p95 "oficial" se leen en el dashboard de Phoenix (ver README).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
from pathlib import Path

import httpx

QUESTIONS = [
    "¿Cómo perciben los clientes el Malbec Reserva y cuánto crecieron sus ventas de 2024 a 2025?",
    "¿Qué pasó con las ventas del Cabernet Sauvignon Clásico entre 2024 y 2025 y qué opinan los clientes?",
    "¿Cuál fue el crecimiento porcentual del Torrontés Joven y cómo es su percepción?",
    "Compará la facturación estimada 2025 de los tres vinos y decime cuál conviene priorizar.",
    "¿Cuánto aumentó el costo de envío por caja y qué tan frecuentes son los reclamos por cajas dañadas?",
]
TERMINAL = {"DONE", "REJECTED", "FAILED"}


def percentile(values: list[float], p: float) -> float:
    """Percentil por rango más cercano (el mismo criterio que usan muchos dashboards)."""
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


async def run_one(client: httpx.AsyncClient, i: int, question: str, auto_approve: bool, timeout_s: float) -> dict:
    t0 = time.perf_counter()
    r = await client.post("/tasks", json={"question": question})
    r.raise_for_status()
    job_id = r.json()["job_id"]
    accepted_ms = (time.perf_counter() - t0) * 1000
    approved = False
    while True:
        job = (await client.get(f"/tasks/{job_id}")).json()
        if job["status"] in TERMINAL:
            break
        if job["status"] == "WAITING_APPROVAL" and auto_approve and not approved:
            await client.post(f"/tasks/{job_id}/approve", json={"approved": True, "reviewer": "load_test"})
            approved = True
        if time.perf_counter() - t0 > timeout_s:
            job["status"] = "TIMEOUT"
            break
        await asyncio.sleep(1)
    total = time.perf_counter() - t0
    print(f"  job {i + 1} {job_id[:8]} → {job['status']:<16} {total:6.1f}s  (POST respondió en {accepted_ms:.0f} ms)")
    return {"job_id": job_id, "question": question, "status": job["status"], "latency_s": round(total, 3),
            "post_ms": round(accepted_ms, 1), "iterations": (job.get("result") or {}).get("iterations"),
            "error": job.get("error")}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("--auto-approve", action="store_true")
    ap.add_argument("--timeout", type=float, default=900)
    args = ap.parse_args()

    questions = [QUESTIONS[i % len(QUESTIONS)] for i in range(args.n)]
    print(f"Lanzando {args.n} peticiones concurrentes contra {args.base_url} ...")
    t0 = time.perf_counter()
    async with httpx.AsyncClient(base_url=args.base_url, timeout=30) as client:
        health = (await client.get("/health")).json()
        print(f"  health: {health}")
        results = await asyncio.gather(*(run_one(client, i, q, args.auto_approve, args.timeout)
                                         for i, q in enumerate(questions)))
    wall = time.perf_counter() - t0

    lat = [r["latency_s"] for r in results if r["status"] in TERMINAL]
    summary = {
        "n": args.n, "wall_time_s": round(wall, 2),
        "status_counts": {s: sum(r["status"] == s for r in results) for s in sorted({r["status"] for r in results})},
        "post_ms_max": max(r["post_ms"] for r in results),
        "latency_p50_s": round(statistics.median(lat), 2) if lat else None,
        "latency_p95_s": round(percentile(lat, 95), 2) if lat else None,
        "latency_max_s": round(max(lat), 2) if lat else None,
        "llm_provider": health.get("llm_provider"), "observability": health.get("observability"),
    }
    print("\nResumen (lado cliente):")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    out = Path("load_test_results")
    out.mkdir(exist_ok=True)
    path = out / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"summary": summary, "jobs": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nGuardado en {path}. Ahora abrí Phoenix (http://localhost:6006) y capturá costo y latencia p95.")


if __name__ == "__main__":
    asyncio.run(main())
