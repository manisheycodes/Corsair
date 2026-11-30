import json

import pandas as pd
import pytest

from app import agent, agent_store, config, data_sources, db, exp_store, experiments, providers, trace
from app.agent_schema import InvestigationRequest
from app.agents import run_investigation
from app.calibrate import calibrate
from app.data_sources import make_synthetic
from app.experiments import run_from_investigation
from app.research_seeds import seed_cases
from app.research_store import initialize as research_init

SITUATION = "Predict which customers will churn next month."
COLUMNS = [
    {"name": "Tenure Months", "type": "int", "unit": "months", "role": "feature", "why": "loyalty"},
    {"name": "monthly_fee", "type": "numeric", "unit": "USD", "role": "feature", "why": "price"},
    {"name": "contract_type", "type": "categorical", "unit": "", "role": "feature", "why": "lock-in"},
    {"name": "is_premium", "type": "boolean", "unit": "", "role": "feature", "why": "tier"},
    {"name": "signup_date", "type": "datetime", "unit": "", "role": "feature", "why": "age"},
    {"name": "customer_id", "type": "string", "unit": "", "role": "identifier", "why": "key"},
    {"name": "churned", "type": "boolean", "unit": "", "role": "target", "why": "label"},
]
FEATURES = ["tenure_months", "monthly_fee", "contract_type", "is_premium", "signup_date"]
DESIGN = {"target_name": "churned", "n_classes": 2, "class_balance": [0.8, 0.2], "noise": 0.2,
          "rows_hint": 500, "columns": COLUMNS, "notes": "Telecom churn."}
PAGE = {"title": "Churn guide", "url": "https://example.org/churn", "content": "Trees work."}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATABASE_PATH", tmp_path / "agent.db")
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
    trace.clear()


def scripted(**overrides):
    """A stand-in model that answers each agent prompt, keyed by its system text."""
    replies = {
        agent.READ: json.dumps({"goal": "Predict churn.", "task_type": "classification", "domain": "telecom",
                                "queries": ["q one", "q two", "q three"]}),
        agent.RECALL: "- Trees usually win.",
        agent.FUSE: "## Recommended approach\n- Use [Churn guide](https://example.org/churn) not [x](https://made.up/x).",
        agent.ALGORITHMS: json.dumps({"algorithms": [{"name": "XGBoost", "family": "boosted trees", "why": "w",
                                                      "strengths": ["s"], "watch_out": "o",
                                                      "key_params": {"max_depth": 6}}]}),
        agent.DATASET: json.dumps(DESIGN),
    }
    replies.update(overrides.pop("replies", {}))

    def complete(system, user, max_tokens=2000, temperature=0.2):
        if system not in replies:
            raise RuntimeError("not scripted")
        return replies[system]
    return complete


@pytest.fixture
def llm(env, monkeypatch):
    monkeypatch.setattr(providers, "llm_ready", lambda: True)
    monkeypatch.setattr(providers, "tavily_ready", lambda: True)
    monkeypatch.setattr(providers, "llm_complete", scripted())
    monkeypatch.setattr(providers, "tavily_search", lambda query, max_results=5: [dict(PAGE)])


def test_offline_run_completes_every_step_deterministically(env):
    run = agent.run_agent(SITUATION, allow_online=True)
    assert [s["name"] for s in run["steps"]] == list(agent.STEPS)
    assert run["mode"] == "offline" and run["web_used"] is False and run["recall"] == ""
    assert len(run["algorithms"]) == 3 and run["dataset_spec"]["designed_by"] == "default"
    again = agent.run_agent(SITUATION, allow_online=True)
    for key in ("goal", "task_type", "briefing", "algorithms", "dataset_spec"):
        assert again[key] == run[key]


@pytest.mark.parametrize("situation", [
    "Segment customers into similar personas.", "Forecast weekly seasonal trend over time.",
    "Estimate the price and cost of a house."])
def test_offline_run_covers_the_other_tasks(env, situation):
    run = agent.run_agent(situation)
    assert len(run["algorithms"]) == 3
    assert run["dataset_spec"]["task_type"] == agent.executable_task(run["task_type"])


def test_llm_run_is_cited_traced_and_persisted(llm):
    run = agent.run_agent(SITUATION, allow_online=True)
    assert run["mode"] == "llm" and run["web_used"] and all(s["status"] == "ok" for s in run["steps"])
    assert "(https://example.org/churn)" in run["briefing"] and "made.up" not in run["briefing"]
    assert [a["name"] for a in run["algorithms"]][0] == "XGBoost" and len(run["algorithms"]) == 3
    assert run["algorithms"][0]["key_params"] == ["max_depth=6"]
    spec = run["dataset_spec"]
    assert spec["feature_names"] == FEATURES and spec["n_features"] == 5
    assert spec["target_name"] == "churned" and spec["class_balance"] == [0.8, 0.2]
    assert agent.get_run(run["id"]) == run and agent.get_run("missing") is None
    assert agent.spec_for(SITUATION) == spec and agent.spec_for("something else") is None
    seen = [e["step"] for e in reversed(trace.recent(200)) if e["kind"] == "agent" and e["run_id"] == run["id"]]
    assert seen == ["start", *agent.STEPS]


def test_online_search_needs_permission(llm, monkeypatch):
    monkeypatch.setattr(providers, "tavily_search", lambda *a, **k: pytest.fail("searched without permission"))
    run = agent.run_agent(SITUATION, allow_online=False)
    assert run["web_used"] is False
    assert next(s for s in run["steps"] if s["name"] == "web")["status"] == "skipped"


def test_one_bad_reply_degrades_only_its_step(llm, monkeypatch):
    monkeypatch.setattr(providers, "llm_complete", scripted(replies={agent.DATASET: "not json", agent.FUSE: ""}))
    run = agent.run_agent(SITUATION, allow_online=True)
    status = {s["name"]: s["status"] for s in run["steps"]}
    assert status["dataset"] == status["fuse"] == "fallback" and status["algorithms"] == "ok"
    assert run["dataset_spec"]["designed_by"] == "default" and run["briefing"]


def test_spec_cleaning_bounds_untrusted_values():
    spec = agent._clean_spec({**DESIGN, "n_classes": 99, "noise": "nan", "class_balance": [1, 2]}, "classification")
    assert spec["n_classes"] == 6 and spec["noise"] == 0.1 and spec["class_balance"] == []
    assert agent._clean_spec(DESIGN, "forecasting")["task_type"] == "regression"
    assert agent._clean_spec(DESIGN, "clustering")["target_name"] == ""
    with pytest.raises(ValueError):
        agent._clean_spec({"columns": COLUMNS[:2]}, "classification")


def test_calibrate_prefers_the_agent_design_and_records_its_source(llm):
    agent.run_agent(SITUATION)
    out = calibrate(SITUATION, "regression")
    assert out["calibrated"] and out["feature_names"] == FEATURES and out["n_features"] == 5
    assert out["task_type"] == "classification" and out["target_name"] == "churned"
    event = next(e for e in trace.recent() if e["kind"] == "calibrate")
    assert event["source"] == "agent" and event["features"] == FEATURES


def test_calibrate_without_a_design_records_the_default(env):
    agent.run_agent(SITUATION)                      # an offline design is not preferred
    out = calibrate(SITUATION, "classification")
    assert out["calibrated"] is False and out["feature_names"] == []
    assert next(e for e in trace.recent() if e["kind"] == "calibrate")["source"] == "default"


def test_synthetic_honours_names_types_balance_and_noise(env):
    kwargs = dict(seed=4, rows=200, feats=5, classes=2, noise=0.2, names=FEATURES, target="churned",
                  balance=[0.8, 0.2], columns=agent._clean_spec(DESIGN, "classification")["columns"])
    ds = make_synthetic("classification", **kwargs)
    frame = pd.read_csv(ds.stored_path)
    assert list(frame.columns) == [*FEATURES, "churned"] and ds.target == "churned"
    assert frame["churned"].value_counts().to_dict() == {0: 160, 1: 40}
    assert pd.api.types.is_integer_dtype(frame["tenure_months"])
    assert pd.api.types.is_float_dtype(frame["monthly_fee"])
    assert set(frame["contract_type"]) <= set("abcd") and set(frame["is_premium"]) == {0, 1}
    assert pd.to_datetime(frame["signup_date"]).notna().all()
    assert make_synthetic("classification", **kwargs).data_version == ds.data_version
    noisier = make_synthetic("classification", **{**kwargs, "noise": 0.9})
    assert noisier.data_version != ds.data_version and noisier.stored_path != ds.stored_path


def test_synthetic_keeps_rare_classes_trainable_and_names_unique(env):
    ds = make_synthetic("classification", rows=40, feats=4, classes=3, names=["a", "a", "target"],
                        balance=[0.96, 0.02, 0.02])
    frame = pd.read_csv(ds.stored_path)
    assert frame["target"].value_counts().min() >= data_sources.MIN_CLASS_ROWS and len(frame) == 40
    assert list(frame.columns) == ["a", "a_2", "target_2", "f3", "target"]


def test_investigation_trains_on_the_agent_design(llm):
    agent.run_agent(SITUATION)
    inv = run_investigation(InvestigationRequest(situation=SITUATION))
    rec = run_from_investigation(inv.id, seed=9, rows=150)
    assert rec.status == "completed", rec.logs
    ds = exp_store.get_dataset(rec.dataset_id)
    assert ds["target"] == "churned" and ds["schema_source"] == "llm" and ds["seed"] == 9 and ds["rows"] == 150
    assert sorted(rec.metrics["features_used"]) == sorted(FEATURES)


def test_agent_design_survives_refinement_and_streaming(llm):
    from app.refinement import refine
    from app.streams import PRESETS, run_stream
    from app.stream_store import initialize
    initialize()
    spec = agent.run_agent(SITUATION)["dataset_spec"]
    ds = make_synthetic("classification", rows=150, feats=5, classes=2, names=FEATURES, target="churned",
                        balance=spec["class_balance"], columns=spec["columns"])
    exp_store.save_dataset(ds)
    report = refine(ds.id, "classification", "churned", seed=3)
    best = exp_store.get_experiment(report.attempts[report.best_attempt].experiment_id)
    stream = run_stream(best["artifact_path"], pd.read_csv(ds.stored_path), "churned", "classification",
                        PRESETS["harsh"], source="t", held_out=False)
    assert stream.n_failures == 0 and stream.n_scored > 0


def test_agent_api(env):
    from fastapi.testclient import TestClient
    from app.main import app

    headers = {"X-API-Key": config.API_KEY}
    with TestClient(app) as client:
        assert client.post("/agent/run", json={"situation": SITUATION}).status_code == 401
        run = client.post("/agent/run", headers=headers, json={"situation": SITUATION}).json()
        assert client.get("/agent/" + run["id"], headers=headers).json() == run
        assert client.get("/agent/missing", headers=headers).status_code == 404
        assert client.get("/app/").status_code == 200 and client.get("/app/agent.css").status_code == 200
