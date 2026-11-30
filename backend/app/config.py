from pathlib import Path
import os
import re

BASE_DIR = Path(__file__).resolve().parents[1]


def _load_env() -> None:
    """Load BASE_DIR/.env into the environment, without overriding real env vars."""
    path = BASE_DIR / ".env"
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip()
        if val[:1] not in {'"', "'"}:
            val = re.split(r"(?:^|\s+)#", val, maxsplit=1)[0]      # drop an inline comment
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_env()

ENVIRONMENT = os.getenv("AUTOBUILD_ENVIRONMENT", "development").lower()
DATA_DIR = Path(os.getenv("AUTOBUILD_DATA_DIR", BASE_DIR / "data")).resolve()
DATABASE_PATH = DATA_DIR / "autobuild.db"
UPLOAD_DIR = DATA_DIR / "uploads"
ARTIFACT_DIR = DATA_DIR / "artifacts"
TEMPLATE_DIR = DATA_DIR / "templates"
API_KEY = os.getenv("AUTOBUILD_API_KEY", "local-development-key")

# --- Optional AI integrations (each degrades gracefully when unset) ---
# One LLM powers the analyst, planner, and agentic coding. Pick a provider with
# LLM_PROVIDER; each provider has its own key + model so you can switch in one line.
_PROVIDERS = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "OPENROUTER_MODEL", "openai/gpt-4o-mini"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "GROQ_MODEL", "llama-3.3-70b-versatile"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", "OPENAI_MODEL", "gpt-4o-mini"),
}
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openrouter").lower()
_base, _keyvar, _modelvar, _defmodel = _PROVIDERS.get(LLM_PROVIDER, _PROVIDERS["openrouter"])
LLM_API_KEY = os.getenv("AUTOBUILD_LLM_API_KEY") or os.getenv(_keyvar)
LLM_BASE_URL = os.getenv("AUTOBUILD_LLM_BASE_URL") or _base
LLM_MODEL = os.getenv("AUTOBUILD_LLM_MODEL") or os.getenv(_modelvar) or _defmodel
# Per-provider tables so the UI can switch provider/model at runtime (keys stay from .env).
PROVIDER_BASES = {k: v[0] for k, v in _PROVIDERS.items()}
PROVIDER_KEYS = {k: os.getenv(v[1]) for k, v in _PROVIDERS.items()}
PROVIDER_MODELS = {k: (os.getenv(v[2]) or v[3]) for k, v in _PROVIDERS.items()}
if os.getenv("AUTOBUILD_LLM_API_KEY"):
    PROVIDER_KEYS[LLM_PROVIDER] = os.getenv("AUTOBUILD_LLM_API_KEY")
if os.getenv("AUTOBUILD_LLM_MODEL"):
    PROVIDER_MODELS[LLM_PROVIDER] = os.getenv("AUTOBUILD_LLM_MODEL")
# Tavily web search for research discovery.
TAVILY_API_KEY = os.getenv("AUTOBUILD_TAVILY_API_KEY") or os.getenv("TAVILY_API_KEY")
# Local semantic embeddings for RAG retrieval (no key; "off" forces lexical).
EMBED_MODEL = os.getenv("AUTOBUILD_EMBED_MODEL") or os.getenv("EMBED_MODEL") or "sentence-transformers/all-MiniLM-L6-v2"
EMBED_ENABLED = os.getenv("AUTOBUILD_EMBEDDINGS", "auto")
# Running generated code is off unless explicitly allowed (it executes with server privileges).
CODEGEN_ALLOW = (os.getenv("AUTOBUILD_CODEGEN_ALLOW") or os.getenv("CODEGEN_ALLOW") or "false").lower() == "true"

CODEX_EXECUTABLE = os.getenv("AUTOBUILD_CODEX_EXECUTABLE")
CODEX_MODEL = os.getenv("AUTOBUILD_CODEX_MODEL")
CODEX_TIMEOUT_SECONDS = int(os.getenv("AUTOBUILD_CODEX_TIMEOUT_SECONDS", "120"))
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
CORS_ORIGINS = tuple(
    origin.strip() for origin in os.getenv("AUTOBUILD_CORS_ORIGINS", "http://localhost:3000,http://localhost:5173").split(",") if origin.strip()
)

if ENVIRONMENT not in {"development", "test", "production"}:
    raise RuntimeError("AUTOBUILD_ENVIRONMENT must be development, test, or production")
if ENVIRONMENT == "production" and API_KEY == "local-development-key":
    raise RuntimeError("AUTOBUILD_API_KEY must be changed before running in production")
if not CORS_ORIGINS:
    raise RuntimeError("Set at least one AUTOBUILD_CORS_ORIGINS value")

for directory in (DATA_DIR, UPLOAD_DIR, ARTIFACT_DIR, TEMPLATE_DIR):
    directory.mkdir(parents=True, exist_ok=True)
