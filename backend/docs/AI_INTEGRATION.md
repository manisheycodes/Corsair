# AI integration — revised plan

Days 1–5 built Corsair as a fully offline, deterministic system. This phase adds three **optional** external-AI capabilities. Each one is isolated behind a capability check and **falls back to the original offline behaviour when its key or library is absent**, so the app still runs with nothing configured and the existing test suite stays green.

## Where AI plugs in — and where it does not

| Subsystem | Offline default | With AI | Enabled by |
|---|---|---|---|
| **RAG retrieval** (research library, used by Days 1–2) | lexical keyword match | local **sentence-transformer embeddings** + cosine over vectors stored in SQLite | a local model being installed (no key) |
| **Web discovery** (Day 2 researcher) | fetches a fixed frontier of URLs | real **Tavily** web search → ranked URLs + content | `AUTOBUILD_TAVILY_API_KEY` |
| **Agentic coding** (Day 3 experiments) | fixed scikit-learn / MLP pipelines | an **LLM writes a full experiment script**, run in an isolated subprocess | an LLM key **and** `AUTOBUILD_CODEGEN_ALLOW=true` |

Everything else — the case store, provenance, data paths, isolated runner, streams, refinement, reports, and the frontend — stays deterministic and unchanged.

## Keys and settings

All optional; unset means "use the offline default".

```
# LLM — OpenAI-compatible, so OpenRouter / Groq / OpenAI all work with one adapter
AUTOBUILD_LLM_API_KEY     = sk-...           # your OpenRouter or Groq key
AUTOBUILD_LLM_BASE_URL    = https://openrouter.ai/api/v1   # or https://api.groq.com/openai/v1
AUTOBUILD_LLM_MODEL       = openai/gpt-4o-mini             # any model your provider serves

# Web search
AUTOBUILD_TAVILY_API_KEY  = tvly-...

# Local embeddings (no key). Set AUTOBUILD_EMBEDDINGS=off to force lexical.
AUTOBUILD_EMBED_MODEL     = sentence-transformers/all-MiniLM-L6-v2

# Running generated code (off by default — it executes with server privileges)
AUTOBUILD_CODEGEN_ALLOW   = false
```

Optional dependencies (install only for the features you want):

```
pip install "openai>=1.40"              # LLM (OpenRouter / Groq / OpenAI)
pip install "tavily-python>=0.5"        # web search
pip install "sentence-transformers>=3"  # local embeddings (pulls in torch)
```

## How each piece behaves

**RAG embeddings.** On startup, each curated case is embedded once with the local model and its vector stored in `case_vectors`. Queries embed and rank by cosine similarity; a result still explains which query terms overlap the case. If the model isn't installed or is turned off, retrieval returns nothing semantic and the deterministic lexical baseline is used instead — identical to before.

**Tavily web search.** When the researcher has an evidence gap and Tavily is configured, discovery runs a real web search and returns the hits as *unreviewed candidates* with their source URLs — it still never rewrites curated claims. Without a key, discovery keeps its bounded URL-fetch behaviour. A Tavily error is recorded, not raised.

**Agentic coding.** `POST /experiments/codegen-run` asks the LLM for one self-contained Python script that reads the dataset, trains a model, saves a joblib artifact, and prints a JSON result. The script runs in a subprocess with a temporary working directory and a wall-clock budget, and the exact script is kept in the run logs. This is gated twice — an LLM key **and** `AUTOBUILD_CODEGEN_ALLOW=true` — because executing generated code runs with the server's privileges. **Keep it to a trusted local machine; never expose this endpoint publicly.** The subprocess provides isolation and a compute bound, not a hardened security sandbox.

## Capability status

`GET /providers` reports which integrations are live (`llm`, `tavily`, `embeddings`, `codegen`) and the active models, so a client can show what's available before offering AI features.

## Verification note

The offline fallbacks and the full Day 1–5 suite are verified. The live AI paths (real LLM, Tavily, and embedding calls) are written against each SDK's documented contract but are **not exercised in CI here** — they require the keys, the libraries, and network access to those providers. Verify them on a machine with the keys set.
