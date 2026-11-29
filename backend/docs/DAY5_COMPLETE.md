# Day 5 — 2026-11-30

Completed: a single-page browser frontend over the whole pipeline, cited report bundles, Markdown and JSON export, and a first-run setup walkthrough. This is the finale — Days 1–4 are now usable end to end from a browser.

Acceptance: a user can go from a situation, through cited research and a plan, to data selection, isolated training, stream simulation, bounded refinement, and a downloadable cited report — all in the browser, against the same API.

Frontend. A dependency-free single page (`frontend/index.html`, `styles.css`, `app.js`) served by the backend at `/app` and reachable from `/`. It walks six steps: **connect → describe a situation → data & training → refinement → stream → report**. Each step calls the existing API with the `X-API-Key` and renders the result, deliberately surfacing the distinctions the system makes rather than hiding them: cited evidence with source links, assumptions tagged by basis, open unknowns, the research decision log, the data version / seed / budget / run logs, every refinement attempt with its kept/failed status, and the stream report's "inference only", "scored only when labels arrive", "held out", and per-window metric. No framework, no build step; state lives in the page.

First-run setup. The connect panel asks for the API base and key, verifies the backend with `/health` and an authenticated probe, shows a live connection indicator, and includes the exact command to start the server. Nothing proceeds until the key works, and the whole thing runs offline on one host.

Cited reports and export. `POST /reports` assembles one bundle from whatever the user points at — an investigation, an experiment, a refinement, a stream — pulling each figure from its stored record and never inventing one. The bundle carries a section per stage, a de-duplicated Sources list from the research citations, and a ready-to-save Markdown rendering. The UI downloads the report as `.md` or `.json`; `GET /reports/{id}/export.md` also serves the Markdown as a file. Reports persist and are retrievable by id.

Verification: the Day 5 report suite passes — the bundle gathers every stage with its sources and a valid Markdown rendering, an empty request is rejected, and the HTTP build/fetch/export endpoints work under the API key. The full cross-day suite passes with no regressions. The frontend is static and validated structurally (JS parses, markup and styles are well-formed, every referenced element exists); it is exercised live against the running backend.

HTTP surface added: `POST /reports`, `GET /reports[/{id}]`, `GET /reports/{id}/export.md`, a `/` → `/app/` redirect, and the static mount at `/app`.

This completes the five-day plan: research → plan → data → isolated training → imperfect stream replay → bounded refinement → cited report, usable from a browser and reproducible throughout. See MASTER_PLAN.md for the full specification.
