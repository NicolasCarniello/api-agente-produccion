"""Configuración de la API (todo por variables de entorno; sin secretos en código)."""

import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# "redis" (producción: RedisSaver) o "memory" (solo tests: InMemorySaver)
CHECKPOINTER = os.getenv("CHECKPOINTER", "redis").lower()
# Los checkpoints de LangGraph en Redis expiran solos (minutos). 0 = no expiran.
CHECKPOINT_TTL_MINUTES = int(os.getenv("CHECKPOINT_TTL_MINUTES", "1440"))

# Jobs
JOB_TTL_SECONDS = int(os.getenv("JOB_TTL_SECONDS", str(7 * 24 * 3600)))
QUEUE_KEY = os.getenv("QUEUE_KEY", "queue:jobs")
WORKER_CONCURRENCY = int(os.getenv("WORKER_CONCURRENCY", "5"))
RUN_WORKER_IN_API = os.getenv("RUN_WORKER_IN_API", "true").lower() == "true"
GRAPH_RECURSION_LIMIT = int(os.getenv("GRAPH_RECURSION_LIMIT", "60"))

# Human-in-the-loop: criterios de "tarea crítica"
HIGH_COST_ITERATIONS = int(os.getenv("HIGH_COST_ITERATIONS", "7"))
PUBLISHED_REPORTS_KEY = os.getenv("PUBLISHED_REPORTS_KEY", "reports:published")

# Observabilidad: "phoenix", "langsmith" o "none"
OBSERVABILITY = os.getenv("OBSERVABILITY", "phoenix").lower()
PHOENIX_PROJECT_NAME = os.getenv("PHOENIX_PROJECT_NAME", "orquestador-multiagente")
PHOENIX_COLLECTOR_ENDPOINT = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006/v1/traces")
