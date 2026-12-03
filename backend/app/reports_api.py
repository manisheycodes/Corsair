"""HTTP surface for Day 5 cited reports."""
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse

from . import report_store
from .report_schema import ReportBundle, ReportRequest
from .reports import build_report

router = APIRouter(prefix="/reports", tags=["Reports"])


@router.post("", response_model=ReportBundle)
def create(payload: ReportRequest):
    try:
        bundle = build_report(payload.investigation_id, payload.experiment_id,
                              payload.refine_id, payload.stream_id, payload.autopilot_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    report_store.save(bundle)
    return bundle


@router.get("")
def reports(limit: int = Query(default=20, ge=1, le=100)):
    return report_store.list_recent(limit)


@router.get("/{rid}", response_model=ReportBundle)
def report(rid: str):
    rec = report_store.get(rid)
    if rec is None:
        raise HTTPException(404, "Report not found")
    return rec


@router.get("/{rid}/export.md", response_class=PlainTextResponse)
def export_markdown(rid: str):
    rec = report_store.get(rid)
    if rec is None:
        raise HTTPException(404, "Report not found")
    return PlainTextResponse(rec["markdown"], media_type="text/markdown",
                             headers={"Content-Disposition": f'attachment; filename="corsair-report-{rid}.md"'})
