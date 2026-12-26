"""Configuration constants for EduMind AI."""

import os
from pathlib import Path


def _load_dotenv() -> None:
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


_load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

# Ollama settings
LLM_MODEL = "qwen3.5:4b"
EMBED_MODEL = "bge-m3"

# Gemini settings
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_EMBED_MODEL = "gemini-embedding-2"
GEMINI_EMBED_DIMENSIONS = 768

# Supabase settings (backend only — never expose the service key to clients)
SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "").strip()
TEST_USER_ID = os.getenv(
    "TEST_USER_ID", "00000000-0000-0000-0000-000000000001"
).strip()

# Deployment settings
FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN", "http://localhost:5173").strip()

# Chunking and retrieval settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4
MAX_DISTANCE = 0.55
