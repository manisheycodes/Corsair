"""Assemble a cited report from whatever stored work the user points at.

Pulls the investigation, experiment, refinement, and stream pieces from their
stores and stitches them into one bundle with a Sources list and a Markdown
rendering ready for download. Every figure comes from a stored record, never
invented here.
"""
from __future__ import annotations

import hashlib

from . import agent, agent_store, autopilot, db, exp_store, stream_store
from .report_schema import ReportBundle, ReportSection


def _sources(inv: dict | None, auto: dict | None = None) -> list[dict[str, str]]:
    cites = [(c.get("title"), c.get("source_url")) for c in inv["plan"].get("citations", [])] if inv else []
    run = agent.get_run(auto["agent_run_id"]) if auto else None
    if run:
        cites += [(s.get("title"), s.get("url")) for part in ("local", "web") for s in run["sources"].get(part, [])]
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for title, url in cites:
        if url and url not in seen:
            seen.add(url)
            out.append({"title": title or url, "url": url})
    return out


def _autopilot_body(run: dict) -> str:
    cfg = run["config"]
    lines = [f"**Status:** {run['status']} · **seed:** {cfg['seed']} · "
             f"**batches:** {cfg['batches']} x {cfg['rows']} rows · **stream scenario:** {cfg['scenario']}", ""]
    pick = run.get("recommendation")
    if pick:
        lines += [f"**Recommended:** {pick['name']} (mean test skill {pick['mean_skill']}, {pick['confidence']})", ""]
    means = (run.get("matrix") or {}).get("mean_skill", {})
    lines.append("**Algorithms (each on a dataset designed for it):**")
    for a in run["algorithms"]:
        line = f"- {a['name']}"
        if a.get("stand_in"):
            line += f" (runs as {a['trainer']})"
        line += f": {a['status']}"
        if a.get("test"):
            line += f" · test {a['test']['metric']} {a['test']['value']}, skill {a['test']['skill']}"
        if means.get(a["key"]) is not None:
            line += f" · mean skill across datasets {means[a['key']]}"
        if a.get("reason"):
            line += f" · {a['reason']}"
        lines.append(line)
    lines += ["", "All autopilot data is synthetic; scores do not establish real-world accuracy."]
    return "\n".join(lines)


def build_report(investigation_id=None, experiment_id=None, refine_id=None, stream_id=None,
                 autopilot_id=None) -> ReportBundle:
    inv = agent_store.get(investigation_id) if investigation_id else None
    exp = exp_store.get_experiment(experiment_id) if experiment_id else None
    ref = stream_store.get_refinement(refine_id) if refine_id else None
    strm = stream_store.get_stream(stream_id) if stream_id else None
    auto = autopilot.get(autopilot_id) if autopilot_id else None
    if not any([inv, exp, ref, strm, auto]):
        raise ValueError("Nothing to report: provide at least one id")

    sections: list[ReportSection] = []
    situation = None
    title = "Corsair report"

    if inv:
        a = inv["analysis"]
        plan = inv["plan"]
        situation = a["situation"]
        title = "Corsair report — " + a["goal"][:60]
        tasks = ", ".join(t["task_type"] for t in plan["candidate_tasks"])
        body = (f"**Goal:** {a['goal']}\n\n**Compatible tasks:** {tasks}\n\n"
                "**Assumptions:**\n"
                + "\n".join(f"- {x['text']} _({x['basis']})_" for x in plan["assumptions"])
                + "\n\n**Open unknowns:**\n"
                + "\n".join(f"- {u}" for u in plan["unknowns"]))
        sections.append(ReportSection(title="Research & plan", body=body, items=plan.get("citations", [])))
        decisions = "\n".join(f"- **{d['step']}** — {d['detail']}" for d in inv["findings"]["decisions"])
        sections.append(ReportSection(title="Research decisions", body=decisions))

    if auto:
        situation = situation or auto["situation"]
        if not inv:
            title = "Corsair report — " + auto["goal"][:60]
        sections.append(ReportSection(title="Autopilot", body=_autopilot_body(auto)))

    if exp:
        ds = exp_store.get_dataset(exp["dataset_id"]) or {}
        prov = ds.get("provenance", {})
        board = exp.get("metrics", {}).get("leaderboard", []) if exp.get("metrics") else []
        rows = "\n".join(f"- {r.get('model')}: {r.get('metric', '')} = {r.get('score')}" for r in board[:8]) or "- (none)"
        body = (f"**Data:** {ds.get('kind', '?')} · version `{exp['data_version']}` · "
                f"source {prov.get('source', '?')} · license {prov.get('license', '?')}\n\n"
                f"**Modality:** {exp['modality']} · **seed:** {exp['seed']} · "
                f"**budget:** {exp['budget']['timeout_s']}s · **status:** {exp['status']}\n\n"
                f"**Leaderboard:**\n{rows}")
        if exp.get("logs"):
            body += "\n\n**Run logs:** " + " / ".join(exp["logs"])[:400]
        sections.append(ReportSection(title="Training (isolated, reproducible)", body=body))
        if ds.get("assumptions"):
            sections.append(ReportSection(title="Data assumptions",
                                          body="\n".join(f"- {x}" for x in ds["assumptions"])))

    if ref:
        rows = []
        for at in ref["attempts"]:
            line = f"- #{at['index']} {at['strategy']} ({at['modality']}): {at['status']}"
            if at.get("metric_value") is not None:
                line += f" · {at['metric_name']}={at['metric_value']}"
            if at.get("kept"):
                line += " · **kept**"
            if at.get("reason"):
                line += f" · {at['reason']}"
            rows.append(line)
        body = (f"**Metric:** {ref['metric_name']} · **stop reason:** {ref['stop_reason']}\n\n"
                f"**Best:** attempt {ref['best_attempt']} = {ref['best_metric']}\n\n"
                f"**Reserved eval version:** `{ref['eval_version']}` — withheld from training\n\n"
                "**Attempts (all logged, failures included):**\n" + "\n".join(rows))
        sections.append(ReportSection(title="Bounded refinement", body=body))

    if strm:
        sc = strm["scenario"]
        body = (f"**Source:** {strm['source']} · **held out:** {strm['held_out']} · **mode:** {strm['mode']}\n\n"
                f"**Scenario:** missingness {sc['missingness']}, noise {sc['noise']}, "
                f"label delay {sc['label_delay']}, drift {sc['drift']}\n\n"
                f"**Events:** {strm['n_events']} · **scored:** {strm['n_scored']} · "
                f"**pending labels:** {strm['n_pending_labels']} · **imputed cells:** {strm['n_missing_cells']} · "
                f"**failures:** {strm['n_failures']}\n\n"
                f"**{strm['metric_name']}:** {strm['metric_value']}\n\n"
                + "\n".join(f"> {n}" for n in strm.get("notes", [])))
        sections.append(ReportSection(title="Stream behaviour", body=body))

    bundle = ReportBundle(
        id=hashlib.sha256(f"{investigation_id}|{experiment_id}|{refine_id}|{stream_id}|{autopilot_id}|{db.now()}"
                          .encode()).hexdigest()[:16],
        created_at=db.now(), title=title, situation=situation,
        investigation_id=investigation_id, experiment_id=experiment_id,
        refine_id=refine_id, stream_id=stream_id, autopilot_id=autopilot_id,
        sections=sections, sources=_sources(inv, auto),
    )
    bundle.markdown = render_markdown(bundle)
    return bundle


def render_markdown(b: ReportBundle) -> str:
    out = [f"# {b.title}", ""]
    if b.situation:
        out += [f"> {b.situation}", ""]
    for section in b.sections:
        out += [f"## {section.title}", "", section.body, ""]
    if b.sources:
        out += ["## Sources", ""] + [f"- [{s['title']}]({s['url']})" for s in b.sources] + [""]
    out += ["---", f"_Compiled {b.created_at} · Corsair_"]
    return "\n".join(out)
