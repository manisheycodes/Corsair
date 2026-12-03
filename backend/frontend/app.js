"use strict";

// ---- tiny helpers ----
const $ = (id) => document.getElementById(id);
const el = (html) => { const d = document.createElement("div"); d.innerHTML = html; return d; };
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const href = (u) => /^https?:\/\//i.test(String(u || "")) ? esc(u) : "#";      // sources are untrusted

const S = { agent: null, auto: null, inv: null, exp: null, ds: null, refine: null, stream: null, report: null };

function base() { return $("base").value.replace(/\/+$/, ""); }
function key() { return $("key").value.trim(); }

function toast(msg) {
  const t = $("toast"); t.textContent = msg; t.classList.remove("hidden");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.add("hidden"), 4200);
}

async function api(path, body, method) {
  const r = await fetch(base() + path, {
    method: method || (body ? "POST" : "GET"),
    headers: { "Content-Type": "application/json", "X-API-Key": key() },
    body: body ? JSON.stringify(body) : undefined,
  });
  const txt = await r.text();
  let data = null; try { data = txt ? JSON.parse(txt) : null; } catch { data = txt; }
  if (!r.ok) {
    const detail = (data && data.detail) ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : r.status;
    throw new Error(detail);
  }
  return data;
}

async function run(btn, fn) {
  btn.classList.add("busy"); btn.disabled = true;
  try { await fn(); }
  catch (e) { toast(e.message || "Request failed"); }
  finally { btn.classList.remove("busy"); btn.disabled = false; }
}

function unlock(id) { const s = $(id); s.classList.remove("locked"); s.scrollIntoView({ behavior: "smooth", block: "center" }); }

// minimal markdown -> html for report bodies
function md(src) {
  const inline = (s) => esc(s)
    .replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\[([^\]]+)\]\((https?:\/\/(?:[^()\s]|\([^()\s]*\))+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  const out = []; let list = false;
  for (const raw of src.split("\n")) {
    const line = raw.trimEnd();
    if (line.startsWith("- ")) { if (!list) { out.push("<ul class='clean'>"); list = true; } out.push("<li>" + inline(line.slice(2)) + "</li>"); continue; }
    if (list) { out.push("</ul>"); list = false; }
    if (!line) continue;
    const head = /^#{1,6}\s+(.*)$/.exec(line);
    if (head) out.push("<h5>" + inline(head[1]) + "</h5>");
    else if (line.startsWith("> ")) out.push("<blockquote>" + inline(line.slice(2)) + "</blockquote>");
    else out.push("<p>" + inline(line) + "</p>");
  }
  if (list) out.push("</ul>");
  return out.join("");
}

// ---- 1. connect ----
$("connect").addEventListener("click", () => run($("connect"), async () => {
  const msg = $("setupmsg"); msg.className = "msg"; msg.textContent = "Checking…";
  const h = await fetch(base() + "/health").then(r => r.json());
  await api("/experiments?limit=1");            // verifies the key
  $("dot").className = "dot ok"; $("connlbl").textContent = "connected · " + (h.environment || "ok");
  msg.className = "msg ok"; msg.textContent = "Connected. Describe a situation below.";
  $("flow").classList.remove("hidden");
  startTrace();
  loadLlm();
  $("s-situation").classList.remove("locked");
  $("s-situation").scrollIntoView({ behavior: "smooth", block: "center" });
}));

// ---- 2. investigate ----
$("investigate").addEventListener("click", () => run($("investigate"), async () => {
  const situation = $("situation").value.trim();
  if (situation.length < 10) return toast("Describe the situation in a sentence or two.");
  const body = { situation, has_dataset: $("hasdata").checked, allow_online: $("online").checked };
  $("out-plan").innerHTML = "";
  S.inv = null;
  S.agent = await runAgent(body);
  renderAgent(S.agent);
  setupAuto(S.agent);
  const inv = await api("/research/investigate", body);
  S.inv = inv; renderPlan(inv); $("s-train").classList.remove("locked"); unlock("s-auto");
}));

// The run answers in one response, so the terminal follows its trace entries meanwhile.
const AGENT_STEPS = ["read", "local", "web", "recall", "fuse", "algorithms", "dataset"];
const MARKS = { ok: "\u2713", fallback: "~", skipped: "-", running: "\u25b6", waiting: "\u00b7" };

async function runAgent(body) {
  let since = 0, runId = null, live = true;
  try { const last = await api("/trace?limit=1"); since = last.length ? last[0].seq : 0; } catch { }
  $("out-agent").innerHTML = terminal([], true);
  const tick = async () => {
    try {
      const events = (await api("/trace?limit=200")).filter(e => e.kind === "agent" && e.seq > since).reverse();
      const start = events.find(e => e.step === "start");
      if (!runId && start) runId = start.run_id;
      const done = events.filter(e => e.run_id === runId && e.step !== "start")
        .map(e => ({ name: e.step, status: e.status, detail: e.detail.replace(/^\w+ \u00b7 /, ""), ms: e.ms }));
      if (live) $("out-agent").innerHTML = terminal(done, true);
    } catch { }
  };
  const timer = setInterval(tick, 600);
  try { return await api("/agent/run", body); }
  catch (e) { $("out-agent").innerHTML = ""; throw e; }
  finally { live = false; clearInterval(timer); }
}

function terminal(steps, live) {
  const done = Object.fromEntries(steps.map(s => [s.name, s]));
  const next = live ? AGENT_STEPS.find(n => !done[n]) : null;
  return `<div class="term">` + AGENT_STEPS.map(n => {
    const s = done[n], state = s ? s.status : (n === next ? "running" : "waiting");
    return `<div class="term-row ${esc(state)}"><span class="term-mark">${MARKS[state] || ""}</span><span class="term-name">${n}</span>`
      + `<span class="term-detail">${s ? esc(s.detail) : ""}</span><span class="term-ms">${s ? s.ms + "ms" : ""}</span></div>`;
  }).join("") + `</div>`;
}

function renderAgent(r) {
  const d = r.dataset_spec;
  let h = terminal(r.steps, false);
  h += `<div class="kv"><span class="pill ${r.mode === "llm" ? "good" : "warn"}">mode <b>${esc(r.mode)}</b></span>`;
  h += `<span class="pill">task <b>${esc(r.task_type)}</b></span><span class="pill">domain <b>${esc(r.domain)}</b></span>`;
  h += `<span class="pill">web <b>${r.web_used ? r.sources.web.length + " sources" : "not used"}</b></span></div>`;
  h += `<h4>Briefing</h4><div class="synth">${md(r.briefing)}</div>`;
  h += `<h4>Algorithms</h4><div class="algos">` + r.algorithms.map(a =>
    `<div class="algo"><div class="algo-name">${esc(a.name)}</div><div class="algo-family">${esc(a.family)}</div><p>${esc(a.why)}</p>`
    + `<ul class="clean">${a.strengths.map(s => `<li>${esc(s)}</li>`).join("")}</ul>`
    + `<p class="algo-watch">${esc(a.watch_out)}</p>${a.key_params.map(p => `<code>${esc(p)}</code>`).join("")}</div>`).join("") + `</div>`;
  h += `<h4>Dataset schema</h4><div class="kv"><span class="pill">target <b>${esc(d.target_name || "none")}</b></span>`;
  h += `<span class="pill">features <b>${d.n_features}</b></span>`;
  if (d.n_classes) h += `<span class="pill">classes <b>${d.n_classes}</b></span>`;
  if (d.class_balance.length) h += `<span class="pill">balance <b>${d.class_balance.map(b => Math.round(b * 100) + "%").join(" / ")}</b></span>`;
  h += `<span class="pill">noise <b>${d.noise}</b></span>${schemaPill(d.designed_by)}</div>`;
  h += `<div class="schema-wrap"><table><tr><th>column</th><th>type</th><th>unit</th><th>role</th><th>why</th></tr>` + d.columns.map(c =>
    `<tr class="${c.role === "target" ? "schema-target" : ""}"><td class="mono">${esc(c.name)}</td><td>${esc(c.type)}</td><td>${esc(c.unit)}</td><td>${esc(c.role)}</td><td>${esc(c.why)}</td></tr>`).join("") + `</table></div>`;
  if (d.notes) h += `<p class="muted">${esc(d.notes)}</p>`;
  $("out-agent").innerHTML = h;
}

function schemaPill(source) {
  return source === "llm" ? `<span class="pill good">schema <b>designed by llm</b></span>` : `<span class="pill warn">schema <b>default</b></span>`;
}

function renderPlan(inv) {
  const a = inv.analysis, p = inv.plan, f = inv.findings;
  let h = "";
  if (f.summary && !(S.agent && S.agent.mode === "llm")) h += `<h4>Research synthesis</h4><div class="synth">${md(f.summary)}</div>`;
  h += `<h4>Goal</h4><p>${esc(a.goal)}</p>`;
  h += `<h4>Compatible tasks</h4><div class="chips">` + p.candidate_tasks.map(t => `<span class="chip">${esc(t.task_type)}</span>`).join("") + `</div>`;
  h += `<h4>Assumptions</h4><ul class="clean">` + p.assumptions.map(x => `<li>${esc(x.text)} <span class="muted">(${esc(x.basis)})</span></li>`).join("") + `</ul>`;
  h += `<h4>Open unknowns</h4><ul class="clean">` + p.unknowns.map(u => `<li>${esc(u)}</li>`).join("") + `</ul>`;
  if (f.evidence && f.evidence.length) {
    h += `<h4>Cited evidence</h4>` + f.evidence.map(c =>
      `<div class="cite">• <a href="${href(c.source_url)}" target="_blank" rel="noopener">${esc(c.title)}</a> <span class="muted">${esc(c.note || "")}</span></div>`).join("");
  }
  h += `<h4>Decision log</h4><ul class="clean">` + f.decisions.map(d => `<li><b>${esc(d.step)}</b> — ${esc(d.detail)}</li>`).join("") + `</ul>`;
  $("out-plan").innerHTML = h;
}

// ---- autopilot ----
const PHASES = { schemas: "schemas", generate: "generate", validate: "validate", train: "train", review: "review", crosscheck: "cross-check", stream: "stream", report: "report" };
let autoTimer = null, autoSeq = 0;

function setupAuto(r) {
  if (autoTimer) return;                       // a run in progress keeps its own view
  $("auto-algos").innerHTML = r.algorithms.map((a, i) =>
    `<label class="chk"><input type="checkbox" data-algo="${i}" checked/> ${esc(a.name)} <span class="muted">${esc(a.family)}</span></label>`).join("");
  $("out-auto").classList.add("hidden");
  planAuto();
}

const autoPicks = () => [...document.querySelectorAll("#auto-algos input:checked")].map(x => +x.dataset.algo);

function planAuto() {
  const n = autoPicks().length, rows = +$("auto-rows").value, b = +$("auto-batches").value;
  $("auto-plan").textContent = n ? `${n} dataset${n > 1 ? "s" : ""}, each with ${b} training batch${b > 1 ? "es" : ""} of ${rows} rows (${rows * b}) plus a validation and a test batch of ${rows}.` : "Choose at least one algorithm.";
  $("auto-go").disabled = !n || !!autoTimer;
}
["auto-rows", "auto-batches", "auto-algos"].forEach(id => $(id).addEventListener("input", planAuto));

$("auto-go").addEventListener("click", () => run($("auto-go"), async () => {
  if (!S.agent) return toast("Investigate a situation first.");
  S.auto = await api("/autopilot/start", {
    agent_run_id: S.agent.id, rows: +$("auto-rows").value, batches: +$("auto-batches").value,
    seed: +$("auto-seed").value, scenario: $("auto-scenario").value, algorithms: autoPicks(),
  });
  autoSeq = 0;
  $("auto-log").innerHTML = ""; $("auto-result").innerHTML = ""; $("auto-reports").innerHTML = "";
  $("out-auto").classList.remove("hidden");
  $("auto-stop").disabled = false;
  autoTimer = setInterval(pollAuto, 1000);
  pollAuto();
}).then(planAuto));

$("auto-stop").addEventListener("click", () => run($("auto-stop"), async () => {
  if (S.auto) await api(`/autopilot/${S.auto.id}/cancel`, {}, "POST");
  toast("Stopping after the current step.");
}));

let autoBusy = false;
async function pollAuto() {
  if (autoBusy || !S.auto) return;             // a slow reply must not overlap the next poll
  autoBusy = true;
  try {
    const s = await api(`/autopilot/${S.auto.id}?after=${autoSeq}`);
    S.auto = s;
    autoLog(s.log);
    renderAuto(s);
    if (s.status !== "running" && s.log.length < 500) {
      clearInterval(autoTimer); autoTimer = null;
      $("auto-stop").disabled = true; planAuto();
    }
  } catch { } finally { autoBusy = false; }
}

const LOGMARK = { cmd: "$", out: " ", ok: "\u2713", warn: "!", err: "\u2717", think: "?", phase: "#" };
function autoLog(lines) {
  if (!lines.length) return;
  const box = $("auto-log"), pinned = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  box.insertAdjacentHTML("beforeend", lines.map(l =>
    `<div class="log-row log-${esc(l.kind)}"><span class="term-mark">${LOGMARK[l.kind] || ""}</span>`
    + (l.algorithm ? `<span class="log-algo">${esc(l.algorithm)}</span>` : "") + `<span class="term-detail">${esc(l.text)}</span></div>`).join(""));
  autoSeq = lines[lines.length - 1].seq;
  if (pinned) box.scrollTop = box.scrollHeight;
}

function renderAuto(s) {
  const done = Object.fromEntries(s.reports.map(r => [r.phase, r]));
  $("auto-phases").innerHTML = Object.keys(PHASES).map(p => {
    const state = done[p] ? (done[p].status === "ok" ? "good" : "warn") : (s.status === "running" && s.phase === p ? "active" : "");
    return `<span class="pill ${state}">${PHASES[p]}</span>`;
  }).join("") + `<span class="pill ${s.status === "completed" ? "good" : s.status === "running" ? "" : "bad"}"><b>${esc(s.status)}</b></span>`;
  $("auto-result").innerHTML = autoResult(s);
  // only append new phase cards, so an open one is not redrawn under the reader
  const shown = $("auto-reports").children.length;
  s.reports.slice(shown).forEach(r => $("auto-reports").insertAdjacentHTML("beforeend", phaseCard(r)));
}

function autoResult(s) {
  let h = s.error ? `<p class="bad">${esc(s.error)}</p>` : "";
  const name = Object.fromEntries(s.algorithms.map(a => [a.key, a.name]));
  if (s.recommendation) {
    const r = s.recommendation;
    h += `<div class="kv"><span class="pill good">recommended <b>${esc(r.name)}</b></span><span class="pill">mean test skill <b>${r.mean_skill}</b></span><span class="pill ${r.confidence === "clear" ? "good" : "warn"}">margin <b>${esc(r.confidence)}</b></span></div>`;
  }
  if (s.summary) h += `<div class="synth">${md(s.summary)}</div>`;
  if (s.matrix) {
    h += `<h4>Test skill: algorithm by dataset</h4><div class="schema-wrap"><table><tr><th>algorithm</th>` + s.matrix.rows.map(k => `<th>${esc(name[k])} data</th>`).join("") + `<th>mean</th></tr>`;
    h += s.matrix.rows.map(k => `<tr class="${s.recommendation && s.recommendation.key === k ? "kept" : ""}"><td>${esc(name[k])}</td>`
      + s.matrix.rows.map(o => `<td>${s.matrix.cells[k][o] ? s.matrix.cells[k][o].skill : "\u2014"}</td>`).join("") + `<td><b>${s.matrix.mean_skill[k] == null ? "\u2014" : s.matrix.mean_skill[k]}</b></td></tr>`).join("") + `</table></div>`;
    h += `<p class="muted">0 is no better than guessing, 1 is perfect. Each column is the dataset shaped for that algorithm, so the mean is the fair comparison.</p>`;
  }
  const ready = s.algorithms.filter(a => a.data);
  if (ready.length) {
    h += `<h4>Datasets</h4><div class="schema-wrap"><table><tr><th>algorithm</th><th>columns</th><th>input layer</th><th>rows</th><th>status</th><th>download</th></tr>` + ready.map(a =>
      `<tr><td>${esc(a.name)}${a.stand_in ? ` <span class="muted">runs as ${esc(a.trainer)}</span>` : ""}</td><td>${a.schema.n_features} <span class="muted">${esc(a.schema.structure)}</span></td>`
      + `<td>${a.input_layer ? `${a.input_layer.raw_columns} \u2192 ${a.input_layer.encoded_width}` : "\u2014"}</td><td>${a.data.train.rows}</td><td>${esc(a.status)}</td>`
      + `<td>${["train", "validation", "test"].map(p => `<button class="ghost small" data-csv="${esc(a.key)}/${p}">${p}</button>`).join(" ")}</td></tr>`).join("") + `</table></div>`;
  }
  if (s.has_report) h += `<div class="row"><button id="auto-md" class="ghost">Download report .md</button></div>`;
  return h;
}

function phaseCard(r) {
  const failed = r.checks.filter(c => !c.ok).length;
  let h = `<details class="phase"><summary><span class="pill ${r.status === "ok" ? "good" : "warn"}">${esc(r.title)}</span> ${esc(r.summary)}</summary>`;
  h += `<h4>What I did</h4><ul class="clean">${r.did.map(d => `<li>${esc(d)}</li>`).join("")}</ul>`;
  if (r.input_layers) {
    h += `<h4>Input layer</h4><div class="schema-wrap"><table><tr><th>algorithm</th><th>shape</th><th>numeric</th><th>categorical</th><th>datetime</th><th>excluded</th></tr>` + Object.entries(r.input_layers).map(([n, l]) =>
      `<tr><td>${esc(n)}</td><td class="mono">${esc(l.shape)}</td><td>${esc(l.numeric.join(", ") || "\u2014")}</td><td>${esc(l.categorical.join(", ") || "\u2014")}</td><td>${esc(l.datetime.join(", ") || "\u2014")}</td><td>${esc(l.excluded.join(", ") || "\u2014")}</td></tr>`).join("") + `</table></div>`;
  }
  if (r.checks.length) h += `<h4>Checks (${r.checks.length - failed} of ${r.checks.length} passed)</h4><ul class="clean">${r.checks.map(c => `<li class="${c.ok ? "" : "bad"}">${c.ok ? "\u2713" : "\u2717"} ${esc(c.name)} <span class="muted">${esc(c.detail)}</span></li>`).join("")}</ul>`;
  h += `<h4>Decision</h4><p>${esc(r.decision)}</p>`;
  h += `<h4>Please check</h4><ul class="clean">${r.please_check.map(p => `<li>${esc(p)}</li>`).join("")}</ul>`;
  return h + `<p class="muted">written by ${esc(r.written_by)} \u00b7 ${r.ms}ms</p></details>`;
}

$("auto-result").addEventListener("click", async (e) => {
  const csv = e.target.dataset && e.target.dataset.csv;
  try {
    if (csv) {
      const r = await fetch(`${base()}/autopilot/${S.auto.id}/data/${csv}`, { headers: { "X-API-Key": key() } });
      if (!r.ok) throw new Error("Dataset not found");
      download(csv.replace("/", "-") + ".csv", await r.text(), "text/csv");
    } else if (e.target.id === "auto-md") {
      download(`corsair-autopilot-${S.auto.id}.md`, (await api(`/autopilot/${S.auto.id}/report`)).markdown, "text/markdown");
    }
  } catch (err) { toast(err.message); }
});

// ---- 3. data + train ----
$("train").addEventListener("click", () => run($("train"), async () => {
  if (!S.inv) return toast("Investigate a situation first.");
  const exp = await api("/experiments/from-investigation/" + S.inv.id, {
    modality: $("modality").value, seed: +$("seed").value, rows: +$("rows").value,
  });
  S.exp = exp;
  let ds = null; try { ds = await api("/experiments/datasets/" + exp.dataset_id); } catch { }
  S.ds = ds;
  renderTrain(exp, ds);
  if (exp.task_type === "clustering") toast("Trained a clustering model — refinement & streaming need labels, so steps 4–5 are skipped.");
  else { unlock("s-refine"); }
  unlock("s-report");
}));

function renderTrain(e, ds) {
  const okc = e.status === "completed" ? "good" : (e.status === "failed" ? "bad" : "warn");
  let h = `<div class="kv"><span class="pill ${okc}"><b>${esc(e.status)}</b></span>`;
  h += `<span class="pill">task <b>${esc(e.task_type)}</b></span>`;
  h += `<span class="pill">modality <b>${esc(e.modality)}</b></span>`;
  h += `<span class="pill">seed <b>${e.seed}</b></span>`;
  h += `<span class="pill">data version <b>${esc(e.data_version)}</b></span>`;
  h += `<span class="pill">budget <b>${e.budget.timeout_s}s</b></span></div>`;
  if (ds && ds.schema_source) {
    h += `<div class="kv"><span class="pill">target <b>${esc(ds.target || "none")}</b></span><span class="pill">columns <b>${esc(ds.cols)}</b></span>${schemaPill(ds.schema_source)}</div>`;
  }
  const board = (e.metrics && e.metrics.leaderboard) || [];
  if (board.length) {
    h += `<h4>Leaderboard</h4><table><tr><th>model</th><th>metric</th><th>score</th></tr>` +
      board.slice(0, 8).map(r => `<tr><td>${esc(r.model)}</td><td>${esc(r.metric || "")}</td><td>${esc(r.score)}</td></tr>`).join("") + `</table>`;
  }
  if (ds && ds.assumptions && ds.assumptions.length) {
    h += `<h4>Data (${esc(ds.kind)}) — provenance</h4><div class="kv"><span class="pill">source <b>${esc(ds.provenance.source)}</b></span><span class="pill">license <b>${esc(ds.provenance.license)}</b></span></div>`;
    h += `<ul class="clean">` + ds.assumptions.map(a => `<li>${esc(a)}</li>`).join("") + `</ul>`;
  }
  if (e.logs && e.logs.length) h += `<h4>Run logs</h4><div class="logbox">${esc(e.logs.join("\n"))}</div>`;
  if (e.reason) h += `<p class="muted">${esc(e.reason)}</p>`;
  $("out-train").innerHTML = h;
}

// ---- 4. refine ----
const targetName = () => (S.ds && S.ds.target) || "target";
$("refine").addEventListener("click", () => run($("refine"), async () => {
  if (!S.exp) return toast("Train a model first.");
  const ref = await api("/streams/refine", {
    dataset_id: S.exp.dataset_id, task_type: S.exp.task_type, target: targetName(), seed: +$("seed").value,
  });
  S.refine = ref; renderRefine(ref); unlock("s-stream");
}));

function renderRefine(r) {
  let h = `<div class="kv"><span class="pill">metric <b>${esc(r.metric_name)}</b></span>`;
  h += `<span class="pill good">best attempt <b>${r.best_attempt}</b> = ${esc(r.best_metric)}</span>`;
  h += `<span class="pill warn">stop: <b>${esc(r.stop_reason)}</b></span>`;
  h += `<span class="pill">reserved eval <b>${esc(r.eval_version)}</b></span></div>`;
  h += `<h4>Attempts (all logged)</h4><table><tr><th>#</th><th>strategy</th><th>modality</th><th>status</th><th>${esc(r.metric_name)}</th><th>kept</th></tr>` +
    r.attempts.map(a => `<tr class="${a.kept ? "kept" : ""}"><td>${a.index}</td><td>${esc(a.strategy)}</td><td>${esc(a.modality)}</td>` +
      `<td class="${a.status === "completed" ? "ok" : "bad"}">${esc(a.status)}${a.reason ? " · " + esc(a.reason) : ""}</td>` +
      `<td>${a.metric_value == null ? "—" : esc(a.metric_value)}</td><td>${a.kept ? "✓" : ""}</td></tr>`).join("") + `</table>`;
  $("out-refine").innerHTML = h;
}

// ---- 5. stream ----
$("stream").addEventListener("click", () => run($("stream"), async () => {
  if (!S.refine) return toast("Refine first.");
  const st = await api("/streams/run", {
    refine_id: S.refine.id, task_type: S.exp.task_type, target: targetName(),
    scenario_name: $("scenario").value, seed: +$("seed").value,
  });
  S.stream = st; renderStream(st);
}));

function renderStream(s) {
  const sc = s.scenario;
  let h = `<div class="kv"><span class="pill good">mode <b>${esc(s.mode)}</b></span>`;
  h += `<span class="pill ${s.held_out ? "good" : "warn"}">held out <b>${s.held_out}</b></span>`;
  h += `<span class="pill">${esc(s.metric_name)} <b>${esc(s.metric_value)}</b></span></div>`;
  h += `<div class="kv"><span class="pill">events <b>${s.n_events}</b></span><span class="pill good">scored <b>${s.n_scored}</b></span>`;
  h += `<span class="pill warn">pending labels <b>${s.n_pending_labels}</b></span><span class="pill">imputed cells <b>${s.n_missing_cells}</b></span>`;
  h += `<span class="pill ${s.n_failures ? "bad" : ""}">failures <b>${s.n_failures}</b></span></div>`;
  h += `<h4>Scenario</h4><div class="kv"><span class="pill">missingness <b>${sc.missingness}</b></span><span class="pill">noise <b>${sc.noise}</b></span><span class="pill">label delay <b>${sc.label_delay}</b></span><span class="pill">drift <b>${sc.drift}</b></span></div>`;
  if (s.windows && s.windows.length) {
    const vals = s.windows.map(w => w.accuracy != null ? w.accuracy : w.mae);
    const max = Math.max(...vals, 0.0001);
    h += `<h4>Windowed ${esc(s.metric_name)}</h4><div class="spark">` + vals.map(v => `<span style="height:${Math.max(6, (v / max) * 100)}%" title="${v}"></span>`).join("") + `</div>`;
  }
  if (s.notes) h += s.notes.map(n => `<blockquote>${esc(n)}</blockquote>`).join("");
  $("out-stream").innerHTML = h;
}

// ---- 6. report ----
$("report").addEventListener("click", () => run($("report"), async () => {
  const body = {};
  if (S.inv) body.investigation_id = S.inv.id;
  if (S.exp) body.experiment_id = S.exp.id;
  if (S.refine) body.refine_id = S.refine.id;
  if (S.stream) body.stream_id = S.stream.id;
  if (!Object.keys(body).length) return toast("Run at least one step first.");
  const b = await api("/reports", body);
  S.report = b; renderReport(b);
  $("dl-md").disabled = false; $("dl-json").disabled = false;
}));

function renderReport(b) {
  let h = `<div class="report"><h3>${esc(b.title)}</h3>`;
  for (const sec of b.sections) h += `<h3>${esc(sec.title)}</h3>` + md(sec.body);
  if (b.sources && b.sources.length) {
    h += `<h4>Sources</h4>` + b.sources.map(s => `<div class="cite">• <a href="${href(s.url)}" target="_blank" rel="noopener">${esc(s.title)}</a></div>`).join("");
  }
  h += `</div>`;
  $("out-report").innerHTML = h;
}

function download(name, text, type) {
  const blob = new Blob([text], { type });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
$("dl-md").addEventListener("click", () => { if (S.report) download(`corsair-report-${S.report.id}.md`, S.report.markdown, "text/markdown"); });
$("dl-json").addEventListener("click", () => { if (S.report) download(`corsair-report-${S.report.id}.json`, JSON.stringify(S.report, null, 2), "application/json"); });


// ---- activity log ----
let traceTimer = null;
function startTrace() { if (traceTimer) return; pollTrace(); traceTimer = setInterval(pollTrace, 2500); }
async function pollTrace() { try { renderTrace(await api("/trace?limit=60")); } catch { } }
const KCLS = { llm: "k-llm", web_search: "k-web", web_fetch: "k-web", embed: "k-emb", codegen_run: "k-code", agent: "k-emb", autopilot: "k-emb", calibrate: "k-code" };
function renderTrace(items) {
  const box = $("act-list");
  if (!items || !items.length) { box.innerHTML = '<div class="muted">No external calls yet. LLM, web search, page fetches and embeddings show here as they happen.</div>'; return; }
  box.innerHTML = items.map(e => {
    const bad = e.ok === false;
    const meta = [e.service, e.ms != null ? e.ms + "ms" : null, e.results != null ? e.results + " results" : null,
      e.reply_chars != null ? e.reply_chars + " chars" : null, e.bytes != null ? e.bytes + " B" : null,
      e.exit_code != null ? "exit " + e.exit_code : null].filter(Boolean).join(" · ");
    const urls = (e.urls && e.urls.length) ? '<div class="act-urls">' + e.urls.map(u => `<a href="${href(u)}" target="_blank" rel="noopener">${esc(u)}</a>`).join("") + "</div>" : "";
    return `<div class="act ${bad ? "act-bad" : ""}"><span class="kbadge ${KCLS[e.kind] || "k-other"}">${esc(e.kind)}</span>`
      + `<div class="act-body"><div class="act-detail">${esc(e.detail)}${bad ? ' <span class="bad">· ' + esc(e.error || "error") + "</span>" : ""}</div>`
      + `<div class="act-meta">${esc(meta)}</div>${urls}</div><div class="act-at">${esc((e.at || "").slice(11, 19))}</div></div>`;
  }).join("");
}
$("act-clear").addEventListener("click", () => run($("act-clear"), async () => { await api("/trace/clear", {}, "POST"); pollTrace(); }));


// ---- LLM provider/model switcher ----
let llmSnap = null;
async function loadLlm() { try { llmSnap = await api("/llm/settings"); renderLlm(); } catch { } }
function renderLlm() {
  if (!llmSnap) return;
  $("llm-provider").innerHTML = llmSnap.providers.map(p =>
    `<option value="${esc(p.name)}" ${p.name === llmSnap.provider ? "selected" : ""}>${esc(p.name)}${p.has_key ? "" : " (no key)"}</option>`).join("");
  setLlmStatus();
  loadModels(llmSnap.provider);
}
function setLlmStatus() {
  const p = llmSnap.providers.find(x => x.name === $("llm-provider").value);
  const el = $("llm-status");
  if (p && !p.has_key) { el.className = "msg err"; el.textContent = `No key for ${p.name} — add its key to .env and restart.`; }
  else { el.className = "msg ok"; el.textContent = `Active: ${llmSnap.provider} · ${llmSnap.model}`; }
}
$("llm-provider").addEventListener("change", () => {
  const p = llmSnap && llmSnap.providers.find(x => x.name === $("llm-provider").value);
  setLlmStatus();
  loadModels($("llm-provider").value);
});
$("llm-apply").addEventListener("click", () => run($("llm-apply"), async () => {
  const prov = $("llm-provider").value, mdl = $("llm-model").value.trim();
  const qs = `?provider=${encodeURIComponent(prov)}&model=${encodeURIComponent(mdl)}`;
  llmSnap = await api("/llm/settings" + qs, {}, "POST");
  renderLlm();
  toast(`LLM set to ${llmSnap.provider} · ${llmSnap.model}`);
}));


async function loadModels(prov) {
  const sel = $("llm-model"), note = $("llm-models-note");
  const pre = (llmSnap && llmSnap.providers.find(p => p.name === prov));
  const current = (pre && pre.model) || (llmSnap && llmSnap.model) || "";
  note.textContent = " · loading models\u2026";
  sel.innerHTML = current ? `<option value="${esc(current)}" selected>${esc(current)}</option>` : "";
  try {
    const r = await api("/llm/models?provider=" + encodeURIComponent(prov));
    let models = r.models || [];
    if (models.length) {
      if (current && !models.includes(current)) models = [current, ...models];
      sel.innerHTML = models.map(m => `<option value="${esc(m)}" ${m === current ? "selected" : ""}>${esc(m)}</option>`).join("");
      note.textContent = ` \u00b7 ${models.length} models live from ${prov}`;
    } else {
      note.textContent = ` \u00b7 no models (check ${prov} key in .env)`;
    }
  } catch { note.textContent = " \u00b7 couldn't fetch models"; }
}
