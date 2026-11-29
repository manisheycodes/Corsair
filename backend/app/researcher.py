"""Retrieval-first researcher.

Starts from the local case library (Day 1), turns matched cases into evidence,
works out which candidate tasks still lack support, and only then — if gaps
remain and online use is allowed — runs bounded targeted discovery. Every step
is recorded as a decision so the trail is inspectable.
"""
from __future__ import annotations

from urllib.parse import urlsplit, urlunsplit

from .agent_schema import Citation, Decision, ProblemAnalysis, ResearchFindings
from .discovery_web import discover as default_discover
from .research_retrieval import search_cases


def _citation(case: dict, matched: list[str]) -> Citation:
    locator = case["evidence"][0]["locator"] if case.get("evidence") else "retrieval"
    note = "matched: " + ", ".join(matched) if matched else "retrieved"
    return Citation(case_id=case["id"], title=case["title"],
                    source_url=case["source_url"], locator=locator, note=note)


def _frontier(hits: list[dict]) -> list[str]:
    """Candidate discovery URLs: the home pages of sources we already trust."""
    seen: list[str] = []
    for hit in hits:
        parts = urlsplit(hit["case"]["source_url"])
        root = urlunsplit((parts.scheme, parts.netloc, "", "", ""))
        if root and root not in seen:
            seen.append(root)
    return seen


def investigate(situation: str, analysis: ProblemAnalysis, allow_online: bool = False,
                discover_fn=None) -> ResearchFindings:
    decisions: list[Decision] = []

    # 1. Retrieve from the local library first, broadly and per candidate task.
    hits = {h["case"]["id"]: h for h in search_cases(situation, limit=6)}
    for task in analysis.candidate_tasks:
        for h in search_cases(situation, task.task_type, limit=3):
            hits.setdefault(h["case"]["id"], h)
    hits = list(hits.values())
    decisions.append(Decision(step="retrieval",
                              detail=f"Searched the local case library first; {len(hits)} case(s) matched."))

    evidence = [_citation(h["case"], h["matched_terms"]) for h in hits]
    covered = {h["case"]["task_type"] for h in hits}

    # 2. Gaps: candidate tasks with no supporting case, and missing data evidence.
    gaps: list[str] = [f"No retrieved case supports the {t.task_type} option."
                       for t in analysis.candidate_tasks if t.task_type not in covered]
    if not analysis.has_dataset:
        gaps.append("No dataset evidence yet; data sourcing is unresolved.")

    # 3. Online discovery only for gaps, only when allowed, always bounded.
    discovery = {"status": "not_requested"}
    attempted = False
    if gaps and allow_online:
        attempted = True
        discovery = (discover_fn or default_discover)(query=situation, urls=_frontier(hits))
        decisions.append(Decision(step="discovery",
                                  detail=f"{len(gaps)} gap(s); ran bounded discovery, status={discovery.get('status')}, "
                                         f"checked={discovery.get('checked', 0)}, failed={discovery.get('failed', 0)}."))
    else:
        why = "online disabled" if gaps else "retrieved evidence already covers the candidates"
        decisions.append(Decision(step="discovery", detail=f"Skipped online discovery ({why})."))

    return ResearchFindings(
        situation=situation.strip(),
        retrieved_case_ids=[h["case"]["id"] for h in hits],
        evidence=evidence,
        gaps=gaps,
        discovery_attempted=attempted,
        discovery=discovery,
        decisions=decisions,
    )
