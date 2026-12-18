"""Configuración central leída de variables de entorno (nunca credenciales en código)."""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv es opcional
    pass

BASE_DIR = Path(__file__).resolve().parent
KB_PATH = BASE_DIR / "data" / "knowledge_base.json"

# Proveedor del LLM: "anthropic" (default), "google" (Gemini, tiene free tier), "openai" o "mock" (offline).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic").lower()
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GOOGLE_MODEL = os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

# Guardas contra el "Supervisor infinito"
MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "8"))       # pasos totales del supervisor
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "2"))         # refinamientos por especialista
MIN_VALIDATION_SCORE = int(os.getenv("MIN_VALIDATION_SCORE", "7"))  # 0-10

# Solo para el modo mock: fuerza un rechazo del validador para mostrar el ciclo de refinamiento.
MOCK_FORCE_REVISION = os.getenv("MOCK_FORCE_REVISION", "1") == "1"

# Si existe, el investigador suma búsqueda web con Tavily.
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
