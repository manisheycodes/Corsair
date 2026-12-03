"""Autopilot: one approval, then every phase runs and reports on its own.

    schemas -> generate -> validate -> train -> review -> crosscheck -> stream -> report

Each recommended algorithm gets its own schema and its own batches of data. The
batches of one dataset share a hidden rule, and two extra batches are withheld:
`validation` informs the agent's decisions, `test` is touched only by the final
scores. Scores on different datasets are not comparable, so `crosscheck` also
trains every algorithm on every dataset.

Checks and numbers are always computed here. A language model, when configured,
designs the schemas, chooses between the allowed review actions and words the
reports; without one a deterministic rule does each of those.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
from pathlib import Path

import pandas as pd

from . import agent, config, db, evaluation, exp_store, providers
from .algorithms import PROFILES, resolve
from .analysis import _json
from .data_sources import _new_id, _version_bytes, make_synthetic
from .exp_schema import Budget, DatasetRecord, ExperimentSpec, Provenance
from .experiments import run_experiment
from .feature_engineering import prepare_features
from .ml import profile_dataset

PHASES = ("schemas", "generate", "validate", "train", "review", "crosscheck", "stream", "report")
TITLES = {"schemas": "Schema per algorithm", "generate": "Batch generation", "validate": "Data checks and input layer",
          "train": "Training", "review": "Agent review", "crosscheck": "Cross-check", "stream": "Stream test",
          "report": "Final report"}
MAX_TRAIN_ROWS = 20000
MAX_STREAM_EVENTS = 400
TRAIN_TIMEOUT_S = 180
VALIDATION_OFFSET, TEST_OFFSET, REPAIR_OFFSET = 1000, 2000, 5000
SEED_STRIDE = 10000       # keeps each algorithm's rows and hidden rule apart
ACCEPT_SKILL = 0.3
MIN_RARE_ROWS = 30         # below this, a rare class is too thin to learn
ACTIONS = ("accept", "more_data", "wider_search")

SCHEMA_PROMPT = (
    "You design a TABULAR dataset schema tailored to ONE algorithm for a described situation. Use only the allowed "
    "column types and at most the stated number of features. Respond with ONLY a JSON object: {noise (float 0-1), "
    "columns (array of feature objects {name (snake_case), type, unit, role ('feature'), why (under 12 words, tied "
    "to this algorithm)}; no target, identifiers, or post-outcome fields), notes (one sentence on why this "
    "arrangement suits the algorithm)}."
)
REPORT_PROMPT = (
    "You are the agent running an ML pipeline, reporting on one finished phase to its owner. Use only the facts "
    "given and never invent numbers. Respond with ONLY a JSON object: {summary (2-3 plain first-person sentences on "
    "what was done and found), decision (one sentence on what happens next and why), please_check (array of 1-3 "
    "short, specific things the owner should confirm)}."
)
REVIEW_PROMPT = (
    "You review trained models using held-out validation skill (0 = no better than guessing, 1 = perfect). For each "
    "key choose exactly one action: accept, more_data (adds training batches), or wider_search (tries more "
    "hyper-parameters). Only pick more_data or wider_search when it could plausibly help. Respond with ONLY a JSON "
    "object {actions: {key: action}, reason (one sentence)}."
)
FINAL_PROMPT = (
    "Write the closing summary of an automated model comparison in Markdown, 120-200 words, using only the facts "
    "given and never inventing numbers. State the recommended algorithm, how robust it looked across datasets, how it "
    "held up in the stream test, and the main limits. All data is synthetic, so make no real-world accuracy claim."
)

_lock = threading.Lock()
_live: dict[str, threading.Event] = {}


class Cancelled(Exception):
    pass


# ---------------- persistence ----------------

def initialize() -> None:
    with db.connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS autopilot_runs (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, status TEXT NOT NULL, run_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS autopilot_log (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, at TEXT NOT NULL,
                phase TEXT NOT NULL, algorithm TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL
            );
        """)


def _save(run: dict) -> None:
    with db.connection() as conn:
        conn.execute("INSERT OR REPLACE INTO autopilot_runs VALUES (?, ?, ?, ?)",
                     (run["id"], run["created_at"], run["status"], db.dump(run)))


def get(run_id: str, after: int = 0) -> dict | None:
    """The run plus its log lines newer than `after`."""
    initialize()
    row = db.fetch_one("SELECT run_json FROM autopilot_runs WHERE id = ?", (run_id,))
    if row is None:
        return None
    run = db.load(row["run_json"])
    if run["status"] == "running" and run_id not in _live:
        run["status"], run["error"] = "interrupted", "The server restarted while this run was in progress."
    run["log"] = [dict(r) for r in db.fetch_all(
        "SELECT seq, at, phase, algorithm, kind, text FROM autopilot_log WHERE run_id = ? AND seq > ? ORDER BY seq LIMIT 500",
        (run_id, after))]
    return run


# ---------------- starting and stopping ----------------

def create(agent_run_id: str, rows: int = 300, batches: int = 3, seed: int = 42, scenario: str = "harsh",
           algorithms: list[int] | None = None) -> dict:
    initialize()
    source = agent.get_run(agent_run_id)
    if source is None:
        raise LookupError(f"Unknown agent run: {agent_run_id}")
    if rows * batches > MAX_TRAIN_ROWS:
        raise ValueError(f"rows x batches must not exceed {MAX_TRAIN_ROWS}")
    task = agent.executable_task(source["task_type"])
    wanted = range(len(source["algorithms"])) if algorithms is None else sorted(set(algorithms))
    picked, keys = [], set()
    for i in wanted:
        if not 0 <= i < len(source["algorithms"]):
            raise ValueError(f"No algorithm at position {i}")
        item = source["algorithms"][i]
        key = base = agent._slug(item["name"]) or f"algorithm_{i}"
        n = 2
        while key in keys:
            key, n = f"{base}_{n}", n + 1
        keys.add(key)
        found = resolve(item["name"], item["family"], task)
        picked.append({"key": key, "name": item["name"], "seed": seed + i * SEED_STRIDE, "trainer": found["trainer"], "kind": found["kind"],
                       "modality": found["modality"], "stand_in": found["stand_in"], "status": "pending"})
    if not picked:
        raise ValueError("Choose at least one algorithm")
    created = db.now()
    run = {"id": hashlib.sha256(f"autopilot|{agent_run_id}|{created}|{time.time_ns()}".encode()).hexdigest()[:20],
           "agent_run_id": agent_run_id, "created_at": created, "finished_at": None, "situation": source["situation"],
           "goal": source["goal"], "task_type": task, "status": "running", "phase": PHASES[0], "error": None,
           "config": {"rows": rows, "batches": batches, "seed": seed, "scenario": scenario},
           "algorithms": picked, "reports": [], "matrix": None, "recommendation": None, "markdown": ""}
    _save(run)
    return run


def start(**kwargs) -> dict:
    """Create a run and execute it in the background; one at a time."""
    with _lock:
        if _live:
            raise RuntimeError("An autopilot run is already in progress")
        run = create(**kwargs)
        _live[run["id"]] = threading.Event()
    threading.Thread(target=execute, args=(run["id"],), name="autopilot", daemon=True).start()
    return run


def cancel(run_id: str) -> bool:
    event = _live.get(run_id)
    if event:
        event.set()
    return event is not None


def execute(run_id: str, executor=None) -> dict:
    """Run every phase in order. Also callable directly, without a thread."""
    event = _live.setdefault(run_id, threading.Event())
    run = get(run_id)
    run.pop("log", None)
    flow = _Flow(run, event, executor)
    try:
        flow.go()
        run["status"] = "completed"
    except Cancelled:
        run["status"], run["error"] = "cancelled", "Stopped on request."
        flow.log("warn", "stopped on request")
    except Exception as exc:
        run["status"], run["error"] = "failed", str(exc)[:300]
        flow.log("err", run["error"])
    finally:
        run["finished_at"] = db.now()
        _save(run)
        _live.pop(run_id, None)
    return run


# ---------------- schema tailoring ----------------

def _finish_schema(columns: list[dict], base: dict, profile: dict, noise: float, notes: str, by: str) -> dict:
    """Fit columns to what the algorithm accepts; target, classes and balance stay the problem's own."""
    allowed, fitted, changed = profile["types"], [], []
    for col in columns[:profile["max_features"]]:
        kind = col["type"] if col["type"] in allowed else "numeric"
        if kind != col["type"]:
            changed.append(f"{col['name']}: {col['type']} -> {kind}")
        fitted.append({**col, "type": kind})
    target = [c for c in base["columns"] if c["role"] == "target"]
    return {"target_name": base["target_name"], "task_type": base["task_type"], "n_classes": base["n_classes"],
            "class_balance": base["class_balance"], "noise": noise, "columns": fitted + target,
            "feature_names": [c["name"] for c in fitted], "n_features": len(fitted), "notes": notes,
            "structure": profile["structure"], "designed_by": by, "adjusted": changed}


def default_schema(base: dict, item: dict, profile: dict) -> dict:
    """The problem's own columns rearranged for the algorithm, with no model call."""
    columns = [dict(c) for c in base["columns"] if c["role"] == "feature"]
    mix = {"tree": ["numeric", "integer", "categorical"], "boosting": ["numeric", "numeric", "integer"]}.get(item["kind"])
    if mix and all(c["type"] == "numeric" for c in columns):
        columns = [{**c, "type": mix[i % len(mix)]} for i, c in enumerate(columns)]
    return _finish_schema(columns, base, profile, base["noise"], f"Arranged for {profile['needs']}.", "default")


# ---------------- the run ----------------

class _Flow:
    def __init__(self, run: dict, cancelled: threading.Event, executor=None):
        self.run, self.cancelled, self.executor = run, cancelled, executor
        self.source = agent.get_run(run["agent_run_id"])
        self.task, self.cfg = run["task_type"], run["config"]
        self.target = self.source["dataset_spec"]["target_name"]
        self.supervised = self.task != "clustering"
        self.folder = config.UPLOAD_DIR / f"autopilot-{run['id']}"
        self.frames: dict[str, dict[str, pd.DataFrame]] = {}

    # ---- helpers ----
    def log(self, kind: str, text: str, item: dict | None = None) -> None:
        with db.connection() as conn:
            conn.execute("INSERT INTO autopilot_log (run_id, at, phase, algorithm, kind, text) VALUES (?, ?, ?, ?, ?, ?)",
                         (self.run["id"], db.now(), self.run["phase"], item["key"] if item else "", kind, str(text)[:600]))

    def tick(self) -> None:
        if self.cancelled.is_set():
            raise Cancelled()

    def alive(self) -> list[dict]:
        return [a for a in self.run["algorithms"] if a["status"] not in {"dropped"}]

    def drop(self, item: dict, reason: str) -> None:
        item["status"], item["reason"] = "dropped", reason
        self.log("err", f"dropped: {reason}", item)

    def ask(self, system: str, user: str, max_tokens: int) -> dict | None:
        if not providers.llm_ready():
            return None
        try:
            reply = providers.llm_complete(system, user, max_tokens=max_tokens)
            return _json(reply)
        except Exception as exc:
            self.log("warn", f"model call failed, using the built-in rule: {str(exc)[:160]}")
            return None

    def record(self, facts: dict, did: list[str], checks: list[dict], decision: str, please_check: list[str],
               started: float, **extra) -> None:
        """Record the phase report; the model may word it, never change its facts."""
        phase = self.run["phase"]
        worded = self.ask(REPORT_PROMPT, f"Situation: {self.run['situation']}\nPhase: {TITLES[phase]}\n"
                          f"Facts: {json.dumps(facts, default=str)[:3500]}\nPlanned next step: {decision}", 1200) or {}
        asks = agent._strings(worded.get("please_check"), 3) or please_check
        summary = agent._text(worded.get("summary"), 700)
        ok = all(c["ok"] for c in checks)
        self.run["reports"].append({
            "phase": phase, "title": TITLES[phase], "status": "ok" if ok else "warn", "did": did, "checks": checks,
            "summary": summary or " ".join(did), "decision": agent._text(worded.get("decision"), 400) or decision,
            "please_check": asks, "written_by": "llm" if summary else "default",
            "ms": round((time.time() - started) * 1000), **extra})
        self.log("ok" if ok else "warn", f"phase complete: {TITLES[phase].lower()}")
        from . import trace
        trace.record("autopilot", f"{phase} · {did[0] if did else 'done'}", ok=True, service="autopilot",
                     ms=round((time.time() - started) * 1000), run_id=self.run["id"], step=phase)
        _save(self.run)

    def go(self) -> None:
        for phase in PHASES:
            self.tick()
            self.run["phase"] = phase
            _save(self.run)
            self.log("phase", TITLES[phase])
            getattr(self, phase)()
            if not self.alive():
                raise RuntimeError("Every algorithm was dropped; see the log for the reasons.")

    # ---- phase 1 ----
    def schemas(self) -> None:
        started, base = time.time(), self.source["dataset_spec"]
        did = []
        for item in self.alive():
            self.tick()
            profile = PROFILES[item["kind"]]
            if item["stand_in"]:
                self.log("warn", f"{item['name']} is not available here; {item['trainer']} stands in", item)
            self.log("cmd", f"design_schema --algorithm {item['trainer']} --needs \"{profile['needs']}\"", item)
            data = self.ask(SCHEMA_PROMPT, f"Situation: {self.run['situation']}\nTask: {self.task}\nTarget: "
                            f"{self.target or 'none'}\nAlgorithm: {item['name']} (runs as {item['trainer']})\n"
                            f"It needs: {profile['needs']}\nAllowed types: {', '.join(profile['types'])}\n"
                            f"Maximum features: {profile['max_features']}\nJSON only.", 2200)
            schema = None
            if data:
                try:
                    clean = agent._clean_spec({**data, "target_name": self.target, "n_classes": base["n_classes"]}, self.task)
                    schema = _finish_schema([c for c in clean["columns"] if c["role"] == "feature"], base, profile,
                                            clean["noise"], clean["notes"], "llm")
                except Exception as exc:
                    self.log("warn", f"unusable schema reply ({str(exc)[:100]}); using the built-in arrangement", item)
            item["schema"] = schema or default_schema(base, item, profile)
            item["status"], item["needs"] = "designed", profile["needs"]
            s = item["schema"]
            for change in s["adjusted"]:
                self.log("warn", f"type adjusted for this algorithm: {change}", item)
            self.log("out", f"{s['n_features']} columns by {s['designed_by']}: {', '.join(s['feature_names'])}", item)
            did.append(f"{item['name']}: {s['n_features']} columns, {s['structure']} signal, noise {s['noise']}, by {s['designed_by']}.")
            _save(self.run)
        checks = [{"name": f"{a['name']} schema fits its algorithm", "ok": True,
                   "detail": f"{len(a['schema']['adjusted'])} column type(s) adjusted"} for a in self.alive()]
        self.record({"schemas": {a["name"]: {"columns": a["schema"]["feature_names"], "needs": a["needs"],
                                             "stand_in": a["stand_in"], "trainer": a["trainer"]} for a in self.alive()}},
                    did, checks, f"Generate {self.cfg['batches']} training batches of {self.cfg['rows']} rows per algorithm.",
                    ["The columns are ones you could really collect before the outcome is known."], started)

    # ---- phase 2 ----
    def make(self, item: dict, part: str, seed: int) -> pd.DataFrame:
        s, rows = item["schema"], self.cfg["rows"]
        self.log("cmd", f"make_synthetic --task {self.task} --part {part} --rows {rows} --seed {seed} "
                        f"--concept-seed {item['seed']} --structure {s['structure']}", item)
        rec = make_synthetic(self.task, seed=seed, rows=rows, feats=s["n_features"], classes=s["n_classes"] or 3,
                             noise=s["noise"], names=s["feature_names"], note=s["notes"], target=self.target or "target",
                             balance=s["class_balance"], columns=s["columns"],
                             source=s["designed_by"], structure=s["structure"], concept_seed=item["seed"],
                             out_dir=self.folder / item["key"] / part)
        item["assumptions"] = rec.assumptions[1:]
        self.log("out", f"{rec.rows} rows x {rec.cols} columns, version {rec.data_version}", item)
        return pd.read_csv(rec.stored_path)

    def build(self, item: dict, offset: int = 0) -> None:
        seed, frames = item["seed"] + offset, []
        for i in range(self.cfg["batches"]):
            self.tick()
            frames.append(self.make(item, f"batch-{i + 1}", seed + i))
        parts = {"train": pd.concat(frames, ignore_index=True),
                 "validation": self.make(item, "validation", seed + VALIDATION_OFFSET),
                 "test": self.make(item, "test", seed + TEST_OFFSET)}
        self.frames[item["key"]] = parts
        item["data"] = {"batches": self.cfg["batches"], "rows_per_batch": self.cfg["rows"], "seed": seed}
        for part in parts:
            self.store(item, part)

    def store(self, item: dict, part: str) -> None:
        """Write one part to disk and register it as a dataset."""
        frame = self.frames[item["key"]][part]
        path = self.folder / item["key"] / f"{part}-{len(frame)}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        version = _version_bytes(path)
        rec = DatasetRecord(
            id=_new_id("autopilot", f"{self.run['id']}|{item['key']}|{part}|{version}"), kind="synthetic",
            filename=path.name, stored_path=str(path), data_version=version, rows=len(frame), cols=frame.shape[1],
            provenance=Provenance(source=f"generated for {item['name']} ({part})", license="synthetic (no license)",
                                  accessibility="local generated"),
            assumptions=[f"{len(frame)} rows, {part} part of run {self.run['id']}.", *item.get("assumptions", [])],
            seed=item["data"]["seed"], target=self.target if self.supervised else "",
            schema_source=item["schema"]["designed_by"], created_at=db.now())
        exp_store.save_dataset(rec)
        item["data"][part] = {"dataset_id": rec.id, "rows": rec.rows, "cols": rec.cols, "version": version}

    def generate(self) -> None:
        started = time.time()
        for item in self.alive():
            try:
                self.build(item)
                item["status"] = "generated"
            except Cancelled:
                raise
            except Exception as exc:
                self.drop(item, f"generation failed: {str(exc)[:160]}")
            _save(self.run)
        good = self.alive()
        self.record({"datasets": {a["name"]: a["data"] for a in good}},
                    [f"{a['name']}: {a['data']['batches']} batch(es), {a['data']['train']['rows']} training rows, plus "
                     f"validation and test batches of {self.cfg['rows']}." for a in good],
                    [{"name": f"{a['name']} generated", "ok": a["status"] != "dropped", "detail": a.get("reason", "")}
                     for a in self.run["algorithms"]],
                    "Check every dataset before any model sees it.",
                    ["Rows and batches are large enough for your use."], started)

    # ---- phase 3 ----
    def inspect(self, item: dict) -> list[dict]:
        parts, s = self.frames[item["key"]], item["schema"]
        train, expected = parts["train"], [*s["feature_names"], *([self.target] if self.supervised else [])]
        held = pd.concat([parts["validation"], parts["test"]])
        overlap = len(train.merge(held.drop_duplicates(), how="inner"))
        data = item["data"]
        want = self.cfg["rows"] * self.cfg["batches"]
        checks = [
            {"name": "columns match the schema", "ok": list(train.columns) == expected, "detail": f"{train.shape[1]} columns"},
            {"name": "row count", "ok": len(train) == want, "detail": f"{len(train)} of {want}"},
            {"name": "no missing cells", "ok": not train.isna().any().any(), "detail": f"{int(train.isna().sum().sum())} missing"},
            # rows made only of coarse values can repeat by chance, so that case is reported but allowed
            {"name": "held-out rows are unseen", "detail": f"{overlap} shared rows",
             "ok": overlap == 0 or all(c["type"] != "numeric" for c in s["columns"] if c["role"] == "feature")},
        ]
        if self.supervised:
            path = Path(exp_store.get_dataset(data["train"]["dataset_id"])["stored_path"])
            _, blockers = profile_dataset(path, self.target, self.task)
            checks.append({"name": "training readiness and leakage", "ok": not blockers, "detail": "; ".join(blockers) or "no blockers"})
            if self.task == "classification":
                counts = train[self.target].value_counts().sort_index()
                checks.append({"name": "every class is present", "ok": len(counts) == s["n_classes"] and counts.min() >= 5,
                               "detail": ", ".join(f"{k}: {v}" for k, v in counts.items())})
                if len(counts) == s["n_classes"]:
                    # advisory: generating more rows fixes it, regenerating the same size does not
                    share = counts.min() / len(train)
                    need = math.ceil(MIN_RARE_ROWS / share / self.cfg["batches"]) if share else 0
                    checks.append({"name": "enough rows of the rarest class", "blocking": False,
                                   "ok": counts.min() >= MIN_RARE_ROWS,
                                   "detail": f"{counts.min()} rows" + ("" if counts.min() >= MIN_RARE_ROWS else
                                             f"; about {need} rows per batch would give {MIN_RARE_ROWS}")})
        return checks

    def input_layer(self, item: dict) -> dict:
        """What the model receives: raw columns, and the width after encoding."""
        train = self.frames[item["key"]]["train"]
        target = self.target if self.supervised else None
        x, preprocess, summary = prepare_features(train, target)
        width = preprocess.fit_transform(x).shape[1]
        return {"raw_columns": x.shape[1], "encoded_width": int(width), "numeric": summary["numeric"],
                "categorical": summary["categorical"], "datetime": summary["datetime"],
                "excluded": summary["excluded_identifiers"], "target": target or "none",
                "shape": f"({len(x)}, {int(width)})"}

    def validate(self) -> None:
        started, did, all_checks, layers = time.time(), [], [], {}
        for item in self.alive():
            self.tick()
            self.log("cmd", "check_dataset --schema --missing --overlap --leakage --balance", item)
            checks = self.inspect(item)
            if not _passed(checks):
                bad = ", ".join(c["name"] for c in checks if not c["ok"] and c.get("blocking", True))
                self.log("warn", f"failed: {bad}; regenerating once with a new seed", item)
                self.build(item, REPAIR_OFFSET)
                item["repaired"] = bad
                checks = self.inspect(item)
            for c in checks:
                self.log("ok" if c["ok"] else "err", f"{c['name']}: {c['detail']}", item)
            all_checks += [{**c, "name": f"{item['name']}: {c['name']}"} for c in checks]
            if not _passed(checks):
                self.drop(item, "data checks still failing after one repair")
                continue
            layer = item["input_layer"] = layers[item["name"]] = self.input_layer(item)
            item["status"] = "validated"
            self.log("out", f"input layer {layer['shape']}: {layer['raw_columns']} raw columns -> {layer['encoded_width']} inputs", item)
            did.append(f"{item['name']}: {len(checks)} checks passed; input layer {layer['raw_columns']} -> {layer['encoded_width']}"
                       + (f" (repaired: {item['repaired']})." if item.get("repaired") else "."))
            _save(self.run)
        self.record({"input_layers": layers, "checks": all_checks}, did, all_checks,
                    "Train each algorithm on its own dataset.",
                    ["The input layer lists no column you would not have at prediction time."], started, input_layers=layers)

    # ---- phase 4 ----
    def fit(self, item: dict, dataset: dict, wide: bool = False, quiet: bool = False):
        """Train one algorithm, and nothing else, on one dataset. Returns the experiment record."""
        ds = exp_store.get_dataset(dataset["dataset_id"])
        self.log("cmd", f"python -m app.run_train job.json out.json  # {item['trainer']} on {ds['filename']}"
                        + (" --wide" if wide else ""), item)
        started = time.time()
        rec = run_experiment(ExperimentSpec(
            dataset_id=ds["id"], task_type=self.task, target=ds["target"] or None, modality=item["modality"],
            seed=self.cfg["seed"], budget=Budget(timeout_s=TRAIN_TIMEOUT_S, max_rows=MAX_TRAIN_ROWS),
            models=[item["trainer"]], wide=wide), executor=self.executor)
        took = round(time.time() - started, 1)
        if rec.status == "completed" and not quiet:
            best = (rec.metrics.get("leaderboard") or [{}])[0]
            self.log("out", f"{best.get('metric')} {_num(best.get('score'))} (cross-validated) in {took}s, "
                            f"params {best.get('best_parameters', {})}", item)
        elif rec.status != "completed":
            self.log("err", f"{rec.reason} {' '.join(rec.logs)[-240:]}", item)
        return rec

    def measure(self, rec, frame: pd.DataFrame, labels) -> dict:
        """Skill of a trained model on held-out rows; clustering reports its silhouette."""
        if not self.supervised:
            board = (rec.metrics.get("leaderboard") or [{}])[0]
            value = round(float(board.get("score") or 0.0), 4)
            return {"metric": "silhouette", "value": value, "baseline": 0.0, "skill": value}
        import joblib
        pred = joblib.load(rec.artifact_path).predict(frame.drop(columns=[self.target]))
        return evaluation.skill(pred, frame[self.target], labels, self.task)

    def train(self) -> None:
        started, did = time.time(), []
        for item in self.alive():
            self.tick()
            rec = self.fit(item, item["data"]["train"])
            if rec.status != "completed" or (self.supervised and not rec.artifact_path):
                self.drop(item, rec.reason or "training produced no model")
                continue
            parts = self.frames[item["key"]]
            score = self.measure(rec, parts["validation"], parts["train"][self.target] if self.supervised else None)
            item["status"], item["experiment_id"], item["validation"] = "trained", rec.id, score
            self.log("ok", f"validation {score['metric']} {score['value']} vs baseline {score['baseline']} (skill {score['skill']})", item)
            did.append(f"{item['name']}: validation {score['metric']} {score['value']}, skill {score['skill']}.")
            _save(self.run)
        self.record({"validation": {a["name"]: a["validation"] for a in self.alive()},
                     "dropped": {a["name"]: a["reason"] for a in self.run["algorithms"] if a["status"] == "dropped"}},
                    did, [{"name": f"{a['name']} beats a naive guess", "ok": a["validation"]["skill"] > 0,
                           "detail": f"skill {a['validation']['skill']}"} for a in self.alive()],
                    "Review each model and improve the weak ones once.",
                    ["Skill is measured on synthetic validation rows, not on real outcomes."], started)

    # ---- phase 5 ----
    def rule(self, item: dict) -> str:
        if not self.supervised or item["validation"]["skill"] >= ACCEPT_SKILL:
            return "accept"
        return "more_data" if item["modality"] == "dl" else "wider_search"

    def improve(self, item: dict, action: str) -> str:
        before, parts = item["validation"], self.frames[item["key"]]
        original = parts["train"]
        dataset = item["data"]["train"]
        if action == "more_data":
            n = min(self.cfg["batches"], (MAX_TRAIN_ROWS - len(original)) // self.cfg["rows"])
            if n < 1:
                return "no room for more rows; kept the first model"
            first = item["data"]["seed"] + self.cfg["batches"]
            extra = [self.make(item, f"extra-{i + 1}", first + i) for i in range(n)]
            parts["train"] = pd.concat([original, *extra], ignore_index=True)
            self.store(item, "train")
        rec = self.fit(item, item["data"]["train"], wide=action == "wider_search")
        if rec.status == "completed" and (rec.artifact_path or not self.supervised):
            after = self.measure(rec, parts["validation"], parts["train"][self.target] if self.supervised else None)
            if after["skill"] > before["skill"]:
                item["experiment_id"], item["validation"], item["wide"] = rec.id, after, action == "wider_search"
                return f"kept: skill {before['skill']} -> {after['skill']}"
            note = f"rejected: skill {before['skill']} -> {after['skill']}"
        else:
            note = "rejected: the retry did not train"
        parts["train"], item["data"]["train"] = original, dataset
        return note

    def review(self) -> None:
        started, did = time.time(), []
        facts = {a["key"]: {"algorithm": a["name"], "skill": a["validation"]["skill"],
                            "train_rows": a["data"]["train"]["rows"],
                            "can_widen": a["modality"] == "ml"} for a in self.alive()}
        chosen, reason = {}, "Built-in rule: accept above a skill of 0.3, otherwise retry once."
        if self.supervised:
            reply = self.ask(REVIEW_PROMPT, json.dumps(facts), 900) or {}
            chosen = reply.get("actions") if isinstance(reply.get("actions"), dict) else {}
            reason = agent._text(reply.get("reason"), 300) or reason
        for item in self.alive():
            self.tick()
            action = chosen.get(item["key"])
            by = "agent"
            if action not in ACTIONS or (action == "wider_search" and item["modality"] == "dl"):
                action, by = self.rule(item), "rule"
            self.log("think", f"{by} chose {action}", item)
            outcome = "accepted as is" if action == "accept" else self.improve(item, action)
            item["review"] = {"action": action, "chosen_by": by, "outcome": outcome}
            item["status"] = "reviewed"
            self.log("ok", outcome, item)
            did.append(f"{item['name']}: {action} ({by}), {outcome}.")
            _save(self.run)
        self.record({"review": {a["name"]: {**a["review"], "validation": a["validation"]} for a in self.alive()}, "reason": reason},
                    did, [{"name": f"{a['name']} reviewed", "ok": True, "detail": a["review"]["outcome"]} for a in self.alive()],
                    "Score every algorithm on every dataset, using the untouched test batches.",
                    ["Each model had at most one retry, judged on validation rows only."], started, reason=reason)

    # ---- phase 6 ----
    def crosscheck(self) -> None:
        started, items = time.time(), self.alive()
        cells: dict[str, dict[str, dict | None]] = {a["key"]: {} for a in items}
        for owner in items:
            parts = self.frames[owner["key"]]
            labels = parts["train"][self.target] if self.supervised else None
            for item in items:
                self.tick()
                try:
                    if item is owner:
                        stored = exp_store.get_experiment(item["experiment_id"])
                        rec = _Record(stored)
                    else:
                        rec = self.fit(item, owner["data"]["train"], wide=bool(item.get("wide")), quiet=True)
                        if rec.status != "completed":
                            raise RuntimeError(rec.reason or "did not train")
                    score = self.measure(rec, parts["test"], labels)
                except Exception as exc:
                    self.log("warn", f"no score on {owner['key']} data: {str(exc)[:120]}", item)
                    cells[item["key"]][owner["key"]] = None
                    continue
                cells[item["key"]][owner["key"]] = score
                if item is owner:
                    item["test"] = score
                self.log("out", f"on {owner['key']} data: {score['metric']} {score['value']}, skill {score['skill']}", item)
        means = {}
        for item in items:
            values = [c["skill"] for c in cells[item["key"]].values() if c]
            # an algorithm that could not be scored somewhere is not ranked on fewer datasets
            means[item["key"]] = round(sum(values) / len(values), 4) if len(values) == len(items) else None
        ranked = sorted((k for k in means if means[k] is not None), key=lambda k: -means[k])
        self.run["matrix"] = {"rows": [a["key"] for a in items], "cells": cells, "mean_skill": means, "ranking": ranked}
        names = {a["key"]: a["name"] for a in items}
        self.record({"mean_skill_across_datasets": {names[k]: v for k, v in means.items()},
                     "cells": {names[k]: {names[o]: (c or {}).get("skill") for o, c in row.items()} for k, row in cells.items()}},
                    [f"{names[k]}: mean test skill {means[k]} across {len(items)} dataset(s)." for k in means],
                    [{"name": f"{names[k]} scored on every dataset", "ok": means[k] is not None,
                      "detail": f"mean skill {means[k]}"} for k in means],
                    "Replay the test batch as an imperfect stream.",
                    ["Each dataset was shaped for its own algorithm, so trust the row averages over any single cell."], started)

    # ---- phase 7 ----
    def stream(self) -> None:
        from .streams import PRESETS, run_stream
        from . import stream_store
        started, did = time.time(), []
        if not self.supervised:
            self.log("warn", "streaming needs labels, so it is skipped for clustering")
            self.record({"skipped": "no labels"}, ["Skipped: streaming needs labels."], [], "Write the report.",
                        ["Judge the clusters with domain knowledge."], started)
            return
        stream_store.initialize()
        for item in self.alive():
            self.tick()
            frame = self.frames[item["key"]]["test"].head(MAX_STREAM_EVENTS)
            self.log("cmd", f"run_stream --scenario {self.cfg['scenario']} --events {len(frame)}", item)
            artifact = exp_store.get_experiment(item["experiment_id"])["artifact_path"]
            out = run_stream(artifact, frame, self.target, self.task, PRESETS[self.cfg["scenario"]],
                             source=f"experiment:{item['experiment_id']}", held_out=True, seed=self.cfg["seed"])
            stream_store.save_stream(out)
            item["stream"] = {"id": out.id, "metric": out.metric_name, "value": out.metric_value,
                              "scored": out.n_scored, "failures": out.n_failures}
            item["status"] = "streamed"
            self.log("ok" if not out.n_failures else "warn",
                     f"{out.metric_name} {out.metric_value} over {out.n_scored} scored events, {out.n_failures} failures", item)
            did.append(f"{item['name']}: {out.metric_name} {out.metric_value}, {out.n_failures} failed event(s).")
            _save(self.run)
        self.record({"scenario": self.cfg["scenario"], "streams": {a["name"]: a["stream"] for a in self.alive()}}, did,
                    [{"name": f"{a['name']} handled every event", "ok": a["stream"]["failures"] == 0,
                      "detail": f"{a['stream']['failures']} failures"} for a in self.alive()],
                    "Compare everything and write the report.", ["The scenario resembles how your live data misbehaves."], started)

    # ---- phase 8 ----
    def report_facts(self) -> dict:
        return {"goal": self.run["goal"], "recommended": self.run["recommendation"],
                "algorithms": [{"name": a["name"], "ran_as": a["trainer"], "stand_in": a["stand_in"],
                                "status": a["status"], "test": a.get("test"), "stream": a.get("stream"),
                                "mean_skill": (self.run["matrix"]["mean_skill"].get(a["key"]) if self.run["matrix"] else None)}
                               for a in self.run["algorithms"]]}

    def _recommend(self) -> dict | None:
        ranked = self.run["matrix"]["ranking"]
        if not ranked:
            return None
        means = self.run["matrix"]["mean_skill"]
        best = next(a for a in self.run["algorithms"] if a["key"] == ranked[0])
        tie = len(ranked) > 1 and means[ranked[0]] - means[ranked[1]] < 0.02
        return {"key": best["key"], "name": best["name"], "trainer": best["trainer"], "mean_skill": means[best["key"]],
                "confidence": "close call" if tie else "clear", "experiment_id": best["experiment_id"]}

    def report(self) -> None:
        started = time.time()
        pick = self.run["recommendation"] = self._recommend()
        summary = ""
        self.log("cmd", "write_report --format markdown")
        if providers.llm_ready():
            try:
                summary = providers.llm_complete(FINAL_PROMPT, json.dumps(self.report_facts(), default=str)[:4000], max_tokens=1200)
                allowed = {s["url"] for group in self.source["sources"].values() for s in group}
                summary = agent._known_links_only(summary, allowed)
            except Exception as exc:
                self.log("warn", f"closing summary failed: {str(exc)[:120]}")
        if not summary:
            summary = (f"**{pick['name']}** had the highest average test skill ({pick['mean_skill']}) across the generated "
                       f"datasets; the margin is a {pick['confidence']}. " if pick else "No algorithm was scored on every dataset. ")
            summary += "All data is synthetic, so this says nothing about real-world accuracy."
        self.run["summary"] = summary
        line = f"Recommended {pick['name']} ({pick['confidence']})." if pick else "No recommendation could be made."
        self.record({"recommendation": pick}, [line, "Wrote the downloadable report."],
                    [{"name": "a winner is supported by every dataset", "ok": bool(pick), "detail": line}],
                    "Finished. Replace synthetic data with real rows before relying on any score.",
                    ["Try the recommended algorithm on a real sample."], started)
        self.run["markdown"] = render_markdown(self.run, self.source)
        _save(self.run)


def _passed(checks: list[dict]) -> bool:
    """Blocking checks decide; advisory ones only warn."""
    return all(c["ok"] for c in checks if c.get("blocking", True))


class _Record:
    """A stored experiment, read like the record `run_experiment` returns."""

    def __init__(self, stored: dict):
        self.metrics, self.artifact_path = stored["metrics"], stored["artifact_path"]


def _num(value) -> str:
    return f"{value:.4f}" if isinstance(value, float) and math.isfinite(value) else str(value)


def render_markdown(run: dict, source: dict) -> str:
    cfg, names = run["config"], {a["key"]: a["name"] for a in run["algorithms"]}
    out = [f"# Autopilot report: {run['goal']}", "", f"> {run['situation']}", "",
           f"Task {run['task_type']} · {cfg['batches']} batch(es) of {cfg['rows']} rows · seed {cfg['seed']} · "
           f"scenario {cfg['scenario']}", "", "## Summary", "", run.get("summary", ""), ""]
    matrix = run["matrix"]
    if matrix:
        out += ["## Test skill: algorithm by dataset", "",
                "0 is no better than guessing, 1 is perfect. Each column is the dataset shaped for that algorithm.", "",
                "| algorithm | " + " | ".join(names[k] for k in matrix["rows"]) + " | mean |",
                "|" + "---|" * (len(matrix["rows"]) + 2)]
        for key in matrix["rows"]:
            row = [matrix["cells"][key].get(o) for o in matrix["rows"]]
            out.append(f"| {names[key]} | " + " | ".join(str(c["skill"]) if c else "-" for c in row)
                       + f" | {matrix['mean_skill'][key]} |")
        out.append("")
    out += ["## Datasets", ""]
    for a in run["algorithms"]:
        s = a.get("schema")
        stand = f" (runs as {a['trainer']})" if a["stand_in"] else ""
        out.append(f"### {a['name']}{stand}")
        out.append("")
        if a["status"] == "dropped":
            out.append(f"Dropped: {a['reason']}")
        if s:
            out += [f"{s['notes']} Signal: {s['structure']}. Noise: {s['noise']}. Designed by {s['designed_by']}.", ""]
            out += [f"- `{c['name']}` ({c['type']}, {c['role']}): {c['why']}" for c in s["columns"]]
        out.append("")
    out += ["## Phase reports", ""]
    for r in run["reports"]:
        out += [f"### {r['title']} ({r['status']})", "", r["summary"], ""]
        out += [f"- {d}" for d in r["did"]]
        failed = [c for c in r["checks"] if not c["ok"]]
        out += [f"- Check failed: {c['name']} ({c['detail']})" for c in failed]
        out += ["", f"**Decision:** {r['decision']}", "", "**Please check:**"]
        out += [f"- {p}" for p in r["please_check"]] + [""]
    links = [*source["sources"]["local"], *source["sources"]["web"]]
    if links:
        out += ["## Sources", ""] + [f"- [{s['title']}]({s['url']})" for s in links] + [""]
    out += ["---", "All data in this report is synthetic. Scores do not establish real-world accuracy."]
    return "\n".join(out)


def public(run: dict) -> dict:
    """The run without the bulky Markdown, for polling."""
    slim = copy.copy(run)
    slim["has_report"] = bool(slim.pop("markdown", ""))
    return slim
