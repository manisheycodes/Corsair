<!-- ░░░░░░░░░░░░░░░░░░░░░░░░░░  CORSAIR  ░░░░░░░░░░░░░░░░░░░░░░░░░░ -->

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0b1020,50:1b6ca8,100:2ecc71&height=210&section=header&text=Corsair&fontSize=84&fontColor=ffffff&fontAlignY=38&desc=Autonomous%20ML%20%2F%20DL%20research%2C%20end%20to%20end&descSize=20&descAlignY=60&animation=fadeIn" alt="Corsair" width="100%"/>

<a href="https://readme-typing-svg.demolab.com">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=21&pause=900&color=1B6CA8&center=true&vCenter=true&width=760&lines=Situation+%E2%86%92+Cited+Research+%E2%86%92+Plan;Data+%E2%86%92+Isolated+Training+%E2%86%92+Artifacts;Stream+Replay+%E2%86%92+Evaluation+%E2%86%92+Refinement;Every+claim+cited.+Every+run+reproducible." alt="what Corsair does"/>
</a>

<br/>

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=for-the-badge&logo=pydantic&logoColor=white)

![Build](https://img.shields.io/badge/Days_1--4-shipped-2ecc71?style=flat-square)
![Tests](https://img.shields.io/badge/tests-passing-2ecc71?style=flat-square)
![Scope](https://img.shields.io/badge/Day_5-frontend_next-f1c40f?style=flat-square)
![Mode](https://img.shields.io/badge/runs-fully_offline-1b6ca8?style=flat-square)

</div>

---

## 🧭 What is Corsair?

**Corsair turns a plain-language problem into a cited, reproducible machine-learning experiment — without you handing it a dataset first.**

You describe a situation. Corsair retrieves evidence from its own cited case library, works out the compatible tasks, writes an experiment plan with its assumptions stated out loud, sources or *generates* the data, trains each candidate **in isolation**, then replays the model against a messy data stream and refines it — logging every decision, citation, seed, and failure along the way.

No black boxes. Retrieved evidence is cited. Synthetic data is labelled synthetic. Scores are called development estimates until proven on held-out data. If Corsair didn't measure it, it doesn't claim it.

> One backend · SQLite · focused Python modules · **runs entirely offline**.

---

## 🗺️ The pipeline

```mermaid
flowchart LR
    A["🌐 Sources"] --> B["📚 Cited case library"]
    B --> C["🔎 Retrieval"]
    C --> D["🧩 Problem analysis"]
    D --> E["🗺️ Experiment plan"]
    E --> F{"📦 Data"}
    F --> G["⬆️ Uploaded"]
    F --> H["🔗 Referenced"]
    F --> I["🧪 Synthetic"]
    G --> J["🧱 Isolated training"]
    H --> J
    I --> J
    J --> K["🌊 Stream replay"]
    K --> L["📊 Metrics & logs"]
    L --> M["🔁 Bounded refinement"]
    M --> N["📄 Cited report"]

    style B fill:#1b6ca8,color:#fff
    style E fill:#1b6ca8,color:#fff
    style J fill:#2ecc71,color:#fff
    style M fill:#2ecc71,color:#fff
    style N fill:#0b1020,color:#fff
```

---

## 🎬 How it works, end to end

```mermaid
sequenceDiagram
    actor U as You
    participant R as Researcher
    participant P as Planner
    participant X as Experiment runner
    participant S as Stream + Refine

    U->>R: Describe a situation (no dataset required)
    R->>R: Retrieve cited cases first
    R->>R: Query online only for missing evidence
    R-->>U: Evidence + gaps + decision log
    P->>P: Build a cited plan + assumptions
    P-->>U: Compatible tasks & candidate models
    U->>X: Pick data — upload / reference / synthesize
    X->>X: Train in isolation (seed · budget · logs)
    X-->>U: Leaderboard + artifact + model card
    U->>S: Replay as a stream, then refine
    S->>S: Noise · missingness · drift · label delay
    S-->>U: Task-specific metrics + best model
```

---

## 🚀 Quickstart

```powershell
cd backend
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:AUTOBUILD_API_KEY = "replace-this-before-sharing"
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open **`http://127.0.0.1:8000/docs`** for the live API explorer. Send `X-API-Key` with every endpoint except `/health`. Set `AUTOBUILD_RESEARCH_REFRESH=false` to stay fully offline — stored cases remain usable.

<details>
<summary><b>▶️ Your first run — from a sentence to a trained model</b></summary>

<br/>

```bash
# 1. Describe a situation — get a cited plan back (no dataset needed)
curl -X POST http://127.0.0.1:8000/research/investigate \
  -H "X-API-Key: $AUTOBUILD_API_KEY" -H "Content-Type: application/json" \
  -d '{"situation": "Predict which customers will churn next month.", "has_dataset": false}'

# 2. Generate a documented, seeded synthetic dataset for it
curl -X POST http://127.0.0.1:8000/experiments/datasets/synthetic \
  -H "X-API-Key: $AUTOBUILD_API_KEY" -H "Content-Type: application/json" \
  -d '{"task_type": "classification", "seed": 42, "rows": 300}'

# 3. Train in isolation — reproducible, budgeted, logged
curl -X POST http://127.0.0.1:8000/experiments/run \
  -H "X-API-Key: $AUTOBUILD_API_KEY" -H "Content-Type: application/json" \
  -d '{"dataset_id": "<id from step 2>", "task_type": "classification", "target": "target"}'

# 4. Refine across strategies, then replay the best model through a harsh stream
curl -X POST http://127.0.0.1:8000/streams/refine \
  -H "X-API-Key: $AUTOBUILD_API_KEY" -H "Content-Type: application/json" \
  -d '{"dataset_id": "<id>", "task_type": "classification", "target": "target"}'
```

</details>

---

## 🧱 The build — five days, one coherent system

| Day | Focus | Status |
|:---:|:------|:------:|
| **1** | Cited case library · SQLite store · provenance · dedup · keyword retrieval · bounded refresh | ✅ Shipped |
| **2** | Problem analyst · retrieval-first researcher · targeted discovery · evidence-backed planner | ✅ Shipped |
| **3** | Uploaded / referenced / synthetic data · isolated runner · ML + supported DL · artifacts | ✅ Shipped |
| **4** | Stream replay · missingness / noise / delay / drift · evaluation · bounded refinement | ✅ Shipped |
| **5** | Unified frontend · cited reports · exports · setup walkthrough | 🔜 Next |

<details>
<summary><b>📚 Day 1 — the cited research foundation</b></summary>

<br/>

Curated cases persist in SQLite and survive restarts. Imports are idempotent — repeating one adds no duplicates, and changed claims keep their history. Retrieval returns citations and explains *why* each case matched. A bounded background refresh checks at most three tracked sources per cycle, capping size and timeout and recording every error. Seed tutorials cover classification, regression, and clustering — labelled as tutorials, never as field deployments.

</details>

<details>
<summary><b>🧩 Day 2 — research &amp; planning agents</b></summary>

<br/>

A **problem analyst** reads a situation (with or without data) into a goal, compatible candidate tasks, assumptions, and explicit unknowns. A **retrieval-first researcher** starts from the local library and only queries online for the gaps it can name, recording its evidence and full decision history. Targeted discovery is bounded and never rewrites curated claims. An **evidence-backed planner** produces a cited plan: model options tied to real cases, or marked as assumptions where none exist.

> **Acceptance:** a situation with *no* dataset still produces a cited plan with assumptions and compatible candidate tasks.

</details>

<details>
<summary><b>🧪 Day 3 — data paths &amp; isolated training</b></summary>

<br/>

Three data paths — **uploaded**, **referenced**, **synthetic** — each carrying provenance (source, license, accessibility) and a content-hash **data version**. Synthetic generation is seeded and records its assumptions, so a no-dataset situation becomes reproducibly trainable. Each candidate trains in its **own subprocess** with a wall-clock **compute budget**; the run records its data version, seed, budget, metrics, artifact, and failure logs. ML covers classification / regression / clustering; a capability-gated MLP is the supported deep-learning modality.

> **Acceptance:** reproducible experiments with data version, seed, resource budget, and failure logs.

</details>

<details>
<summary><b>🌊 Day 4 — stream replay &amp; bounded refinement</b></summary>

<br/>

A trained model is replayed one event at a time under composable degradations — **missingness, noise, drift, and label delay**. This is stream *inference*, not online learning, and the report says so. Events are scored **only once their label has arrived**, with the metric appropriate to the task. Refinement reserves an **untouched evaluation split**, tries a small set of declared strategies, keeps the best by the declared metric, logs **every** attempt (successes *and* failures), and stops on the first of: attempt cap, time budget, or no improvement.

> **Acceptance:** all attempts logged · task-specific comparisons · stop by budget, attempts, or lack of improvement.

</details>

---

## 🧰 API at a glance

<details>
<summary><b>📖 Full endpoint reference (click to expand)</b></summary>

<br/>

**Research library — Day 1**
| Method | Path | Does |
|---|---|---|
| `GET` | `/research/cases` | List cases with citations, evidence, unknowns |
| `POST` | `/research/cases` | Idempotent import of a case array |
| `GET` | `/research/cases/{id}` | A case and its revision history |
| `GET` | `/research/search` | Cited retrieval with matched-term explanations |
| `POST` · `GET` | `/research/refresh` | Schedule / inspect bounded source refresh |

**Research agents — Day 2**
| Method | Path | Does |
|---|---|---|
| `POST` | `/research/analyze` | Situation → goal, tasks, assumptions, unknowns |
| `POST` | `/research/investigate` | Full analyze → research → cited plan, persisted |
| `GET` | `/research/investigations[/{id}]` | Stored evidence + decision history |

**Experiments — Day 3**
| Method | Path | Does |
|---|---|---|
| `POST` | `/experiments/datasets/synthetic` | Generate a seeded, documented dataset |
| `POST` | `/experiments/datasets/referenced` | Register a dataset by reference |
| `POST` | `/experiments/run` | Isolated, budgeted, reproducible training |
| `POST` | `/experiments/from-investigation/{id}` | A Day 2 plan → a trained experiment |
| `GET` | `/experiments[/{id}]` · `/datasets[/{id}]` | Inspect runs and datasets |

**Streams &amp; refinement — Day 4**
| Method | Path | Does |
|---|---|---|
| `POST` | `/streams/refine` | Bounded refinement over declared strategies |
| `POST` | `/streams/run` | Replay a model through an imperfect stream |
| `GET` | `/streams[/{id}]` · `/streams/refine[/{id}]` | Inspect stream & refinement reports |

All of the above use the existing `X-API-Key`. `/health` and `/docs` are open.

</details>

<details>
<summary><b>🤝 Optional Codex advisor</b></summary>

<br/>

Corsair can call a locally installed, authenticated Codex CLI to explain the current project, dataset profile, leaderboard, or model card. Check `GET /codex/status`, then ask `POST /projects/{project_id}/codex-advice` with `{"question": "..."}`. It runs `codex exec` in read-only, non-interactive, ephemeral mode and sends summarized metadata — never raw uploaded rows. Configure with `AUTOBUILD_CODEX_EXECUTABLE`, `AUTOBUILD_CODEX_MODEL`, `AUTOBUILD_CODEX_TIMEOUT_SECONDS`.

</details>

---

## ✅ Testing

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest tests -q
```

Tests run against a dedicated local database with mocked source requests, and exercise the full workflow: cited retrieval, the research-to-plan agents, isolated training with real ML and DL, reproducibility, stream replay under every scenario, and bounded refinement with its complete attempt log.

---

## 🔭 Scope &amp; honesty

<table>
<tr><td width="50%" valign="top">

**What it is**
- A private, local, **offline-capable** research engine
- Evidence-cited, provenance-tracked, reproducible
- One FastAPI backend + SQLite, no orchestration frameworks

</td><td width="50%" valign="top">

**What it isn't (yet)**
- No multi-user identities, Docker, Redis, or Postgres
- Synthetic performance ≠ real-world accuracy
- Scores are development estimates until confirmed on untouched data
- Deep learning here is a scikit-learn MLP, not a large/transformer model

</td></tr>
</table>

The full specification and day-by-day contracts live in **[docs/MASTER_PLAN.md](docs/MASTER_PLAN.md)**.

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2ecc71,50:1b6ca8,100:0b1020&height=120&section=footer" width="100%"/>

<sub>Corsair · a local autonomous ML/DL research application</sub>

</div>
