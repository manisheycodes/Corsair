from pathlib import Path

import pytest

from app import db, agent_store, exp_store, stream_store, report_store, data_sources, experiments
from app.research_store import initialize as research_init
from app.research_seeds import seed_cases
from app.agent_schema import InvestigationRequest
from app.agents import run_investigation
from app.experiments import run_from_investigation
from app.refinement import refine
from app.streams import PRESETS, run_stream
from app.reports import build_report


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATABASE_PATH", tmp_path / "r.db")
    monkeypatch.setattr(data_sources, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(experiments, "ARTIFACT_DIR", tmp_path / "artifacts")
    monkeypatch.setattr("app.refinement.UPLOAD_DIR", tmp_path / "uploads")
    db.initialize()
    research_init()
    agent_store.initialize()
    exp_store.initialize()
    stream_store.initialize()
    report_store.initialize()
    seed_cases()


def _full_run():
    inv = run_investigation(InvestigationRequest(
        situation="Recognize handwritten digits from pixel images.", has_dataset=False))
    exp = run_from_investigation(inv.id, modality="ml", seed=5, rows=140)
    rep = refine(exp.dataset_id, "classification", "target", seed=5)
    stream_store.save_refinement(rep)
    best = exp_store.get_experiment(rep.best_experiment_id)
    frame = data_sources._read(Path(rep.eval_path))
    strm = run_stream(best["artifact_path"], frame, "target", "classification",
                      PRESETS["harsh"], source=f"refinement-eval:{rep.id}", held_out=True)
    stream_store.save_stream(strm)
    return inv, exp, rep, strm


def test_report_bundles_every_stage_with_sources(env):
    inv, exp, rep, strm = _full_run()
    b = build_report(investigation_id=inv.id, experiment_id=exp.id, refine_id=rep.id, stream_id=strm.id)
    titles = [s.title for s in b.sections]
    assert "Research & plan" in titles and "Bounded refinement" in titles and "Stream behaviour" in titles
    assert any("Training" in t for t in titles)
    assert b.situation and b.sources
    assert b.markdown.startswith("# Corsair report") and "## Sources" in b.markdown
    assert "Reserved eval version" in b.markdown and "inference" in b.markdown.lower()


def test_report_requires_at_least_one_id(env):
    with pytest.raises(ValueError):
        build_report()


def test_reports_api_build_fetch_and_export(env, monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app

    monkeypatch.setenv("AUTOBUILD_RESEARCH_REFRESH", "false")
    headers = {"X-API-Key": "local-development-key"}
    inv, exp, rep, strm = _full_run()
    with TestClient(app) as client:
        bundle = client.post("/reports", headers=headers, json={
            "investigation_id": inv.id, "experiment_id": exp.id,
            "refine_id": rep.id, "stream_id": strm.id}).json()
        assert bundle["sections"] and bundle["markdown"]
        got = client.get("/reports/" + bundle["id"], headers=headers)
        assert got.status_code == 200 and got.json()["id"] == bundle["id"]
        md = client.get(f"/reports/{bundle['id']}/export.md", headers=headers)
        assert md.status_code == 200 and md.text.startswith("# Corsair report")
        assert "attachment" in md.headers.get("content-disposition", "")
        assert client.post("/reports", headers=headers, json={}).status_code == 400
