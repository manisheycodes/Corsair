from pathlib import Path

import pytest

from app import db, agent_store, exp_store, dl, data_sources, experiments
from app.research_store import initialize as research_init
from app.research_seeds import seed_cases
from app.agent_schema import InvestigationRequest
from app.agents import run_investigation
from app.data_sources import make_synthetic, register_referenced, register_uploaded
from app.exp_schema import Budget, ExperimentSpec
from app.experiments import run_experiment, run_from_investigation, subprocess_execute


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATABASE_PATH", tmp_path / "exp.db")
    monkeypatch.setattr(data_sources, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(experiments, "ARTIFACT_DIR", tmp_path / "artifacts")
    db.initialize()
    research_init()
    agent_store.initialize()
    exp_store.initialize()
    seed_cases()


def test_synthetic_is_seeded_reproducible_and_documented(env):
    a = make_synthetic("classification", seed=1, rows=120)
    b = make_synthetic("classification", seed=1, rows=120)
    assert a.data_version == b.data_version
    assert a.seed == 1 and a.assumptions and a.provenance.source == "generated"
    assert make_synthetic("regression", seed=1, rows=120).data_version != a.data_version


def test_referenced_retains_provenance_without_downloading(env):
    rec = register_referenced("https://example.org/data.csv", license="CC-BY-4.0")
    assert rec.stored_path == "" and rec.provenance.license == "CC-BY-4.0"
    assert "not downloaded" in rec.provenance.accessibility


def test_uploaded_is_registered_and_versioned(env, tmp_path):
    import pandas as pd
    p = tmp_path / "mine.csv"
    pd.DataFrame({"a": range(40), "b": range(40, 80), "target": [0, 1] * 20}).to_csv(p, index=False)
    rec = register_uploaded(p, source="my export", license="internal")
    assert rec.kind == "uploaded" and rec.rows == 40 and rec.data_version


def test_isolated_run_records_version_seed_budget_and_artifact(env):
    ds = make_synthetic("classification", seed=42, rows=140)
    exp_store.save_dataset(ds)
    rec = run_experiment(ExperimentSpec(dataset_id=ds.id, task_type="classification",
                                        target="target", seed=42, budget=Budget(timeout_s=120)))
    assert rec.status == "completed", rec.logs
    assert rec.data_version == ds.data_version and rec.seed == 42
    assert rec.metrics.get("best_model") and Path(rec.artifact_path).exists()
    again = run_experiment(ExperimentSpec(dataset_id=ds.id, task_type="classification",
                                          target="target", seed=42, budget=Budget(timeout_s=120)))
    assert again.metrics["leaderboard"] == rec.metrics["leaderboard"]  # reproducible


def test_deep_learning_modality_trains_when_supported(env):
    ds = make_synthetic("classification", seed=3, rows=140)
    exp_store.save_dataset(ds)
    rec = run_experiment(ExperimentSpec(dataset_id=ds.id, task_type="classification",
                                        target="target", modality="dl", budget=Budget(timeout_s=180)))
    assert rec.status == "completed", rec.logs
    assert rec.metrics.get("best_model") == "mlp_neural_network"


def test_deep_learning_modality_is_skipped_when_unavailable(env, monkeypatch):
    monkeypatch.setattr(dl, "supported", lambda: False)
    ds = make_synthetic("classification", seed=3, rows=120)
    exp_store.save_dataset(ds)
    rec = run_experiment(ExperimentSpec(dataset_id=ds.id, task_type="classification",
                                        target="target", modality="dl"))
    assert rec.status == "skipped" and "unavailable" in rec.reason.lower()


def test_subprocess_isolation_logs_failures_and_enforces_budget(env):
    ok, result, logs = subprocess_execute({"modality": "stub", "fail": True, "fail_msg": "boom"}, 30)
    assert ok is False and result is None and any("boom" in line for line in logs)
    ok2, _, logs2 = subprocess_execute({"modality": "stub", "sleep": 5}, 1)
    assert ok2 is False and any("timed out" in line for line in logs2)


def test_referenced_without_file_is_skipped(env):
    ref = register_referenced("https://example.org/data.csv")
    exp_store.save_dataset(ref)
    rec = run_experiment(ExperimentSpec(dataset_id=ref.id, task_type="classification", target="target"))
    assert rec.status == "skipped" and "not downloaded" in rec.reason.lower()


def test_investigation_runs_through_to_a_trained_experiment(env):
    inv = run_investigation(InvestigationRequest(
        situation="Recognize handwritten digits from pixel images.", has_dataset=False))
    rec = run_from_investigation(inv.id, modality="ml", seed=5, rows=140)
    assert rec.status == "completed" and rec.investigation_id == inv.id
    used = exp_store.get_dataset(rec.dataset_id)
    assert used["kind"] == "synthetic" and used["seed"] == 5


def test_experiments_api_run_and_fetch(env, monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app

    monkeypatch.setenv("AUTOBUILD_RESEARCH_REFRESH", "false")
    headers = {"X-API-Key": "local-development-key"}
    with TestClient(app) as client:
        ds = client.post("/experiments/datasets/synthetic", headers=headers,
                         json={"task_type": "classification", "seed": 2, "rows": 140}).json()
        run = client.post("/experiments/run", headers=headers, json={
            "dataset_id": ds["id"], "task_type": "classification", "target": "target",
            "seed": 42, "budget": {"timeout_s": 120, "max_rows": 20000}}).json()
        assert run["status"] == "completed" and run["data_version"] == ds["data_version"]
        fetched = client.get("/experiments/" + run["id"], headers=headers)
        assert fetched.status_code == 200 and fetched.json()["artifact_path"]
