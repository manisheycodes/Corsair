import pytest

from app import db, agent_store
from app.research_store import initialize, list_cases
from app.research_seeds import seed_cases
from app.agent_schema import InvestigationRequest
from app.analysis import analyze_problem
from app.researcher import investigate
from app.planner import plan
from app.agents import run_investigation
from app.discovery_web import discover


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATABASE_PATH", tmp_path / "agents.db")
    db.initialize()
    initialize()
    agent_store.initialize()
    seed_cases()


def test_analyst_reads_goal_tasks_and_unknowns(library):
    a = analyze_problem("Predict which customers will churn next month.", has_dataset=False)
    assert a.candidate_tasks and a.candidate_tasks[0].score >= 1
    assert any(x.basis == "stated" and "No dataset" in x.text for x in a.assumptions)
    assert a.unknowns
    broad = analyze_problem("We have a spreadsheet and want something useful.", has_dataset=True)
    assert len(broad.candidate_tasks) == 3 and all(t.score == 0 for t in broad.candidate_tasks)


def test_researcher_retrieves_first_and_records_decisions(library):
    a = analyze_problem("Recognize handwritten digits from pixel images.", has_dataset=False)
    findings = investigate("Recognize handwritten digits from pixel images.", a, allow_online=False)
    assert findings.retrieved_case_ids
    assert findings.evidence and all(c.source_url.startswith("https://") for c in findings.evidence)
    assert any(d.step == "retrieval" for d in findings.decisions)
    assert findings.discovery_attempted is False


def test_discovery_runs_only_for_gaps_without_touching_curated_cases(library):
    def fake(url):
        return "<html><title>Churn guide</title><h2>Modelling churn</h2></html>"

    a = analyze_problem("Predict customer churn next month.", has_dataset=False)
    findings = investigate(
        "Predict customer churn next month.", a, allow_online=True,
        discover_fn=lambda query, urls: discover(query, urls=["https://a.test/x", "https://b.test/y"], fetcher=fake),
    )
    assert findings.discovery_attempted is True
    assert findings.discovery["status"] == "completed" and findings.discovery["checked"] == 2
    assert all(c["confidence"] == "extracted_unreviewed" for c in findings.discovery["candidates"])
    assert len(list_cases()) == 3  # discovery never writes curated cases


def test_discovery_is_bounded_and_records_failures(library):
    def boom(url):
        raise OSError("offline fixture")

    out = discover("q", urls=["https://x/1", "https://x/2", "https://x/3", "https://x/4"], fetcher=boom)
    assert out["checked"] == 3 and out["failed"] == 3 and len(out["errors"]) == 3


def test_no_dataset_situation_produces_a_cited_plan(library):
    a = analyze_problem("Recognize handwritten digits from pixel images.", has_dataset=False)
    findings = investigate("Recognize handwritten digits from pixel images.", a, allow_online=False)
    p = plan(a, findings)
    assert p.candidate_tasks
    assert p.citations
    assert any(m.evidence_strength == "cited" for m in p.model_options)
    assert p.assumptions and p.unknowns
    kinds = {ds.kind for ds in p.data_strategy}
    assert {"referenced", "synthetic"} <= kinds


def test_investigation_persists_evidence_and_decisions(library):
    inv = run_investigation(InvestigationRequest(
        situation="Recognize handwritten digits from pixel images.", has_dataset=False, allow_online=False))
    stored = agent_store.get(inv.id)
    assert stored and stored["id"] == inv.id
    assert stored["plan"]["citations"]
    assert stored["findings"]["decisions"]
    assert any(r["id"] == inv.id for r in agent_store.list_recent())


def test_agents_api_investigate_and_fetch(library, monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app

    monkeypatch.setenv("AUTOBUILD_RESEARCH_REFRESH", "false")
    headers = {"X-API-Key": "local-development-key"}
    with TestClient(app) as client:
        assert client.post("/research/investigate", json={"situation": "Recognize handwritten digits from pixel images."}).status_code == 401
        created = client.post(
            "/research/investigate",
            headers=headers,
            json={"situation": "Recognize handwritten digits from pixel images.", "has_dataset": False},
        ).json()
        assert created["plan"]["citations"]
        assert created["plan"]["candidate_tasks"]
        fetched = client.get("/research/investigations/" + created["id"], headers=headers)
        assert fetched.status_code == 200 and fetched.json()["id"] == created["id"]
        assert client.get("/research/investigations/missing", headers=headers).status_code == 404
        listed = client.get("/research/investigations", headers=headers).json()
        assert any(item["id"] == created["id"] for item in listed)
