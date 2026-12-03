import json
import threading
import time

import numpy as np
import pandas as pd
import pytest

from app import agent, agent_store, autopilot, config, data_sources, db, evaluation, exp_store, experiments, providers
from app.algorithms import PROFILES, resolve, trainable
from app.data_sources import make_synthetic
from app.research_seeds import seed_cases
from app.research_store import initialize as research_init
from app.search import candidate_search_spaces, select_candidates

SITUATION = "Classify whether a loan will default, to flag risk."
CONFIG = dict(rows=60, batches=2, seed=7)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATABASE_PATH", tmp_path / "auto.db")
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(data_sources, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(experiments, "ARTIFACT_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(config, "EMBED_ENABLED", "off")
    monkeypatch.setattr(providers, "llm_ready", lambda: False)
    monkeypatch.setattr(providers, "tavily_ready", lambda: False)
    db.initialize()
    research_init()
    agent_store.initialize()
    exp_store.initialize()
    seed_cases()


def in_process(job, timeout_s):
    """Train without a subprocess, to keep the whole-pipeline tests quick."""
    from app.run_train import run
    try:
        return True, json.loads(json.dumps(run(job), default=str)), []
    except Exception as exc:
        return False, None, [str(exc)]


def test_every_trainable_algorithm_resolves_to_itself():
    for task in ("classification", "regression", "clustering"):
        for name in trainable(task):
            found = resolve(name, "", task)
            assert found["trainer"] == name and not found["stand_in"], (task, name, found)


@pytest.mark.parametrize("name,task,trainer,stand_in", [
    ("Random Forest", "classification", "random_forest", False),
    ("Linear Regression", "regression", "linear_regression", False),
    ("XGBoost", "classification", "hist_gradient_boosting", True),
    ("Lasso", "regression", "ridge", True),
    ("HDBSCAN", "clustering", "dbscan", True),
    ("Something Novel", "classification", "random_forest", True)])
def test_named_algorithms_map_to_trainers_and_admit_stand_ins(name, task, trainer, stand_in):
    found = resolve(name, "", task)
    assert (found["trainer"], found["stand_in"]) == (trainer, stand_in)


def test_search_can_be_limited_and_widened():
    assert list(select_candidates("classification", ["decision_tree"])) == ["decision_tree"]
    assert select_candidates("classification").keys() == candidate_search_spaces("classification").keys()
    wide = select_candidates("regression", ["ridge"], wide=True)["ridge"].parameter_grid["model__alpha"]
    assert len(wide) == 5
    with pytest.raises(ValueError):
        select_candidates("classification", ["nope"])


def test_skill_ignores_majority_guessing_and_rewards_perfection():
    truth = np.array([0] * 90 + [1] * 10)
    assert evaluation.skill(np.zeros(100, int), truth, truth, "classification")["skill"] == 0
    assert evaluation.skill(truth, truth, truth, "classification")["skill"] == 1
    y = np.arange(10.0)
    assert evaluation.skill(y, y, y, "regression")["skill"] == 1


@pytest.mark.parametrize("structure", ["linear", "threshold", "interaction", "smooth"])
def test_batches_share_one_hidden_rule_but_not_rows(env, structure):
    kwargs = dict(rows=400, feats=4, classes=2, noise=0.0, structure=structure, concept_seed=1)
    a, b = (pd.read_csv(make_synthetic("classification", seed=s, **kwargs).stored_path) for s in (1, 2))
    other = pd.read_csv(make_synthetic("classification", seed=2, **{**kwargs, "concept_seed": 99}).stored_path)
    assert not a.merge(b).shape[0]
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(random_state=0).fit(a.drop(columns="target"), a["target"])

    def accuracy(frame):
        return (model.predict(frame.drop(columns="target")) == frame["target"]).mean()
    assert accuracy(b) > 0.8 and accuracy(b) > accuracy(other) + 0.1


def test_schemas_differ_by_algorithm_and_keep_the_problem(env):
    base = agent.default_spec("classification")
    made = {kind: autopilot.default_schema(base, {"kind": kind}, PROFILES[kind]) for kind in ("linear", "tree", "distance")}
    assert {s["structure"] for s in made.values()} == {"linear", "threshold", "smooth"}
    assert any(c["type"] == "categorical" for c in made["tree"]["columns"] if c["role"] == "feature")
    assert all(c["type"] == "numeric" for c in made["distance"]["columns"] if c["role"] == "feature")
    assert {s["target_name"] for s in made.values()} == {"target"}


def test_offline_run_completes_every_phase_with_reports(env):
    source = agent.run_agent(SITUATION)
    run = autopilot.execute(autopilot.create(source["id"], **CONFIG)["id"], executor=in_process)
    assert run["status"] == "completed", run["error"]
    assert [r["phase"] for r in run["reports"]] == list(autopilot.PHASES)
    assert all(r["did"] and r["decision"] and r["please_check"] and r["written_by"] == "default" for r in run["reports"])
    seen = set()
    for item in run["algorithms"]:
        assert item["status"] == "streamed" and item["stream"]["failures"] == 0
        assert item["data"]["train"]["rows"] >= 120 and item["data"]["test"]["rows"] == 60
        assert item["input_layer"]["encoded_width"] >= item["input_layer"]["raw_columns"] > 0
        rec = exp_store.get_experiment(item["experiment_id"])
        assert [r["model"] for r in rec["metrics"]["leaderboard"]] == [item["trainer"]]   # only its own algorithm
        seen.add(item["data"]["train"]["version"])
    assert len(seen) == 3                                                                 # one dataset each
    matrix = run["matrix"]
    assert all(matrix["cells"][a][b] for a in matrix["rows"] for b in matrix["rows"])
    assert run["recommendation"]["key"] == matrix["ranking"][0]
    assert "## Phase reports" in run["markdown"] and "synthetic" in run["markdown"]

    stored = autopilot.get(run["id"])
    kinds = {line["kind"] for line in stored["log"]}
    assert {"phase", "cmd", "out", "ok"} <= kinds
    last = stored["log"][-1]["seq"]
    assert autopilot.get(run["id"], after=last)["log"] == []


def test_same_config_generates_the_same_data(env):
    source = agent.run_agent(SITUATION)

    def versions():
        run = autopilot.create(source["id"], **CONFIG)
        flow = autopilot._Flow(run, threading.Event())
        flow.schemas()
        flow.generate()
        return [a["data"]["train"]["version"] for a in run["algorithms"]]
    assert versions() == versions()


def test_regression_and_clustering_runs_complete(env):
    for text in ("Estimate the price and cost of a house.", "Segment customers into similar personas."):
        source = agent.run_agent(text)
        run = autopilot.execute(autopilot.create(source["id"], **CONFIG)["id"], executor=in_process)
        assert run["status"] == "completed", run["error"]
        assert run["reports"][-1]["phase"] == "report"


def test_model_reply_tailors_schema_and_chooses_review_action(env, monkeypatch):
    source = agent.run_agent(SITUATION)

    def complete(system, user, max_tokens=2000, temperature=0.2):
        if system == autopilot.SCHEMA_PROMPT:
            return json.dumps({"noise": 0.2, "notes": "n", "columns": [
                {"name": f"income_{i}", "type": "categorical", "role": "feature", "why": "w"} for i in range(4)]})
        if system == autopilot.REVIEW_PROMPT:
            return json.dumps({"actions": {k: "more_data" for k in json.loads(user)}, "reason": "more rows"})
        if system == autopilot.REPORT_PROMPT:
            return json.dumps({"summary": "I did it.", "decision": "Next.", "please_check": ["this"]})
        return "Closing [bad](https://made.up/x) words."
    monkeypatch.setattr(providers, "llm_ready", lambda: True)
    monkeypatch.setattr(providers, "llm_complete", complete)
    run = autopilot.execute(autopilot.create(source["id"], **CONFIG)["id"], executor=in_process)
    assert run["status"] == "completed", run["error"]
    linear = next(a for a in run["algorithms"] if a["kind"] == "linear")
    assert linear["schema"]["designed_by"] == "llm" and len(linear["schema"]["adjusted"]) == 4
    assert all(a["review"]["action"] == "more_data" and a["review"]["chosen_by"] == "agent" for a in run["algorithms"])
    assert run["reports"][0]["written_by"] == "llm" and "made.up" not in run["markdown"]


def test_failed_training_drops_one_algorithm_and_continues(env):
    source = agent.run_agent(SITUATION)

    def flaky(job, timeout_s):
        return (False, None, ["boom"]) if job["models"] == ["random_forest"] else in_process(job, timeout_s)
    run = autopilot.execute(autopilot.create(source["id"], **CONFIG)["id"], executor=flaky)
    assert run["status"] == "completed"
    assert [a["status"] for a in run["algorithms"]].count("dropped") == 1
    assert len(run["matrix"]["rows"]) == 2


def test_bad_data_is_regenerated_once_then_dropped(env, monkeypatch):
    source = agent.run_agent(SITUATION)
    run = autopilot.create(source["id"], algorithms=[0], **CONFIG)
    real, calls = autopilot._Flow.make, []

    def broken(self, item, part, seed):
        calls.append(seed)
        frame = real(self, item, part, seed)
        frame.iloc[0, 0] = None
        return frame
    monkeypatch.setattr(autopilot._Flow, "make", broken)
    out = autopilot.execute(run["id"], executor=in_process)
    assert out["status"] == "failed" and out["algorithms"][0]["status"] == "dropped"
    assert any(seed >= autopilot.REPAIR_OFFSET for seed in calls) and len(calls) == 8      # two builds, no more


def test_thin_rare_class_warns_without_dropping(env, monkeypatch):
    source = agent.run_agent(SITUATION)
    run = autopilot.create(source["id"], algorithms=[0], **CONFIG)
    spec = dict(source["dataset_spec"], n_classes=2, class_balance=[0.95, 0.05])
    monkeypatch.setattr(autopilot.agent, "get_run", lambda rid: {**source, "dataset_spec": spec})
    flow = autopilot._Flow(run, threading.Event())
    flow.schemas()
    flow.generate()
    flow.validate()
    item = run["algorithms"][0]
    rare = next(c for c in run["reports"][-1]["checks"] if c["name"].endswith("enough rows of the rarest class"))
    assert item["status"] == "validated" and not rare["ok"] and "rows per batch" in rare["detail"]
    assert run["reports"][-1]["status"] == "warn" and "repaired" not in item


def test_report_continues_from_the_recommended_model(env, monkeypatch):
    from app import report_store, stream_store
    from app.reports import build_report
    from app.refinement import refine
    source = agent.run_agent(SITUATION)
    run = autopilot.execute(autopilot.create(source["id"], algorithms=[0], **CONFIG)["id"], executor=in_process)
    exp = exp_store.get_experiment(run["recommendation"]["experiment_id"])
    ds = exp_store.get_dataset(exp["dataset_id"])
    assert ds["target"] and exp["task_type"] == run["task_type"]           # what steps 4 and 5 are handed
    stream_store.initialize()
    report_store.initialize()
    ref = refine(exp["dataset_id"], exp["task_type"], ds["target"], seed=run["config"]["seed"],
                 executor=in_process)
    stream_store.save_refinement(ref)
    bundle = build_report(autopilot_id=run["id"], experiment_id=exp["id"], refine_id=ref.id)
    titles = [s.title for s in bundle.sections]
    assert titles[0] == "Autopilot" and "Bounded refinement" in titles
    assert run["recommendation"]["name"] in bundle.sections[0].body and "synthetic" in bundle.sections[0].body
    assert bundle.autopilot_id == run["id"] and bundle.situation == SITUATION and "## Autopilot" in bundle.markdown

    cited = {**source, "sources": {"local": [], "web": [{"title": "Credit risk study", "url": "https://example.org/risk"}]}}
    monkeypatch.setattr(agent, "get_run", lambda rid: cited)
    sourced = build_report(autopilot_id=run["id"])
    assert sourced.sources == [{"title": "Credit risk study", "url": "https://example.org/risk"}]


def test_cancel_and_restart_are_reported(env):
    source = agent.run_agent(SITUATION)
    run = autopilot.create(source["id"], **CONFIG)
    assert autopilot.get(run["id"])["status"] == "interrupted"       # running in storage, not in this process
    autopilot._live[run["id"]] = threading.Event()
    assert autopilot.cancel(run["id"]) is True
    assert autopilot.execute(run["id"], executor=in_process)["status"] == "cancelled"
    assert autopilot.cancel(run["id"]) is False


def test_create_rejects_bad_requests(env):
    source = agent.run_agent(SITUATION)
    with pytest.raises(LookupError):
        autopilot.create("missing")
    with pytest.raises(ValueError):
        autopilot.create(source["id"], rows=5000, batches=20)
    with pytest.raises(ValueError):
        autopilot.create(source["id"], algorithms=[9])
    with pytest.raises(ValueError):
        autopilot.create(source["id"], algorithms=[])


def test_autopilot_api_runs_in_the_background(env, monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app

    monkeypatch.setattr(experiments, "subprocess_execute", in_process)
    headers = {"X-API-Key": config.API_KEY}
    with TestClient(app) as client:
        source = client.post("/agent/run", headers=headers, json={"situation": SITUATION}).json()
        body = {"agent_run_id": source["id"], "algorithms": [0], **CONFIG}
        assert client.post("/autopilot/start", json=body).status_code == 401
        assert client.post("/autopilot/start", headers=headers, json={**body, "rows": 1}).status_code == 422
        assert client.post("/autopilot/start", headers=headers, json={**body, "agent_run_id": "x"}).status_code == 404
        run = client.post("/autopilot/start", headers=headers, json=body).json()
        assert client.post("/autopilot/start", headers=headers, json=body).status_code == 409
        url = "/autopilot/" + run["id"]
        for _ in range(300):
            state = client.get(url, headers=headers).json()
            if state["status"] != "running":
                break
            time.sleep(0.2)
        assert state["status"] == "completed" and state["has_report"], state["error"]
        assert client.get(url + "/report", headers=headers).json()["markdown"].startswith("# Autopilot report")
        key = state["algorithms"][0]["key"]
        csv = client.get(f"{url}/data/{key}/train", headers=headers)
        assert csv.status_code == 200 and len(csv.text.splitlines()) >= 121
        assert client.get(f"{url}/data/{key}/..%2F..%2Fdb", headers=headers).status_code == 404
        assert client.get("/autopilot/missing", headers=headers).status_code == 404
