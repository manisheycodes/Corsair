from pathlib import Path

import pytest

from app import db, exp_store, stream_store, dl, data_sources, experiments
from app.research_store import initialize as research_init
from app.data_sources import make_synthetic
from app.exp_schema import Budget, ExperimentSpec
from app.experiments import run_experiment
from app.evaluation import split_frame, score_artifact
from app.streams import PRESETS, run_stream
from app.stream_schema import RefineBudget, StreamScenario
from app.refinement import refine


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATABASE_PATH", tmp_path / "s.db")
    monkeypatch.setattr(data_sources, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(experiments, "ARTIFACT_DIR", tmp_path / "artifacts")
    monkeypatch.setattr("app.refinement.UPLOAD_DIR", tmp_path / "uploads")
    db.initialize()
    research_init()
    exp_store.initialize()
    stream_store.initialize()


def _trained(task="classification", rows=160, seed=42):
    ds = make_synthetic(task, seed=seed, rows=rows)
    exp_store.save_dataset(ds)
    rec = run_experiment(ExperimentSpec(dataset_id=ds.id, task_type=task, target="target",
                                        seed=seed, budget=Budget(timeout_s=120)))
    assert rec.status == "completed", rec.logs
    return ds, rec


def test_split_reserves_untouched_eval(env):
    ds = make_synthetic("classification", seed=1, rows=100)
    frame = data_sources._read(Path(ds.stored_path))
    tr, ev = split_frame(frame, seed=1)
    assert len(tr) + len(ev) == len(frame) and len(ev) == 25
    assert not set(map(tuple, tr.values)) & set(map(tuple, ev.values))


def test_score_artifact_on_eval(env):
    ds, rec = _trained("classification")
    frame = data_sources._read(Path(ds.stored_path))
    _, ev = split_frame(frame, seed=42)
    name, value = score_artifact(rec.artifact_path, ev, "target", "classification")
    assert name == "accuracy" and 0.0 <= value <= 1.0


def test_stream_clean_scores_every_event(env):
    ds, rec = _trained("classification")
    frame = data_sources._read(Path(ds.stored_path))
    report = run_stream(rec.artifact_path, frame, "target", "classification",
                        PRESETS["clean"], source="t", held_out=False)
    assert report.n_events == len(frame) and report.n_scored == len(frame)
    assert report.n_pending_labels == 0 and report.metric_value is not None
    assert report.mode == "inference"


def test_stream_label_delay_defers_scoring(env):
    ds, rec = _trained("classification")
    frame = data_sources._read(Path(ds.stored_path))
    report = run_stream(rec.artifact_path, frame, "target", "classification",
                        StreamScenario(label_delay=5), source="t", held_out=False)
    assert report.n_pending_labels == 5 and report.n_scored == len(frame) - 5


def test_stream_missingness_and_noise_are_robust(env):
    ds, rec = _trained("classification")
    frame = data_sources._read(Path(ds.stored_path))
    report = run_stream(rec.artifact_path, frame, "target", "classification",
                        StreamScenario(missingness=0.3, noise=0.5), source="t", held_out=True)
    assert report.n_missing_cells > 0 and report.n_failures == 0
    assert any("withheld from training" in n for n in report.notes)


def test_refinement_runs_real_attempts_and_picks_best(env):
    ds = make_synthetic("classification", seed=2, rows=160)
    exp_store.save_dataset(ds)
    report = refine(ds.id, "classification", "target", seed=2)
    assert report.attempts and any(a.status == "completed" for a in report.attempts)
    assert report.best_experiment_id and report.best_metric is not None
    assert report.stop_reason and report.eval_version and report.train_version
    assert sum(1 for a in report.attempts if a.kept) >= 1


def test_refinement_stops_on_no_improvement_and_logs_all(env):
    ds = make_synthetic("classification", seed=2, rows=120)
    exp_store.save_dataset(ds)
    scores = iter([0.80, 0.70, 0.60])

    def stub_exec(job, timeout):
        art = Path(job["artifact"])
        art.parent.mkdir(parents=True, exist_ok=True)
        art.write_text("model")                         # satisfy artifact-exists check
        return True, {"best_model": "stub", "leaderboard": []}, ["ok"]

    def stub_score(artifact):
        return "accuracy", next(scores)

    report = refine(ds.id, "classification", "target", budget=RefineBudget(patience=2),
                    executor=stub_exec, score_fn=stub_score)
    assert report.stop_reason == "no_improvement"
    assert [a.kept for a in report.attempts] == [True, False, False]
    assert report.best_attempt == 0 and report.best_metric == 0.80


def test_refinement_logs_failed_attempts(env):
    ds = make_synthetic("classification", seed=2, rows=120)
    exp_store.save_dataset(ds)

    def failing(job, timeout):
        return False, None, ["stderr: boom", "exit code 1"]

    report = refine(ds.id, "classification", "target", executor=failing)
    assert report.attempts and all(a.status == "failed" for a in report.attempts)
    assert report.best_experiment_id is None


def test_streams_api_refine_then_stream(env, monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app

    monkeypatch.setenv("AUTOBUILD_RESEARCH_REFRESH", "false")
    headers = {"X-API-Key": "local-development-key"}
    ds = make_synthetic("classification", seed=7, rows=160)
    exp_store.save_dataset(ds)
    with TestClient(app) as client:
        rep = client.post("/streams/refine", headers=headers, json={
            "dataset_id": ds.id, "task_type": "classification", "target": "target", "seed": 7}).json()
        assert rep["best_experiment_id"] and rep["attempts"]
        stream = client.post("/streams/run", headers=headers, json={
            "refine_id": rep["id"], "task_type": "classification", "target": "target",
            "scenario_name": "harsh", "seed": 7}).json()
        assert stream["held_out"] is True and stream["n_events"] > 0
        assert client.get("/streams/" + stream["id"], headers=headers).status_code == 200
