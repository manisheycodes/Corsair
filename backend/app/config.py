from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parents[1]
ENVIRONMENT = os.getenv("AUTOBUILD_ENVIRONMENT", "development").lower()
DATA_DIR = Path(os.getenv("AUTOBUILD_DATA_DIR", BASE_DIR / "data")).resolve()
DATABASE_PATH = DATA_DIR / "autobuild.db"
UPLOAD_DIR = DATA_DIR / "uploads"
ARTIFACT_DIR = DATA_DIR / "artifacts"
TEMPLATE_DIR = DATA_DIR / "templates"
API_KEY = os.getenv("AUTOBUILD_API_KEY", "local-development-key")

# --- Optional AI integrations (each degrades gracefully when unset) ---
# LLM for agentic coding — OpenAI-compatible, so OpenRouter / Groq / OpenAI all work.
LLM_API_KEY = os.getenv("AUTOBUILD_LLM_API_KEY")
LLM_BASE_URL = os.getenv("AUTOBUILD_LLM_BASE_URL", "https://openrouter.ai/api/v1")
LLM_MODEL = os.getenv("AUTOBUILD_LLM_MODEL", "openai/gpt-4o-mini")
# Tavily web search for research discovery.
TAVILY_API_KEY = os.getenv("AUTOBUILD_TAVILY_API_KEY") or os.getenv("TAVILY_API_KEY")
# Local semantic embeddings for RAG retrieval (no key; "off" forces lexical).
EMBED_MODEL = os.getenv("AUTOBUILD_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBED_ENABLED = os.getenv("AUTOBUILD_EMBEDDINGS", "auto")
# Running generated code is off unless explicitly allowed (it executes with server privileges).
CODEGEN_ALLOW = os.getenv("AUTOBUILD_CODEGEN_ALLOW", "false").lower() == "true"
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
