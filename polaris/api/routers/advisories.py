"""Advisories: rule-generated, plus the optional LLM briefing wrapper."""

from __future__ import annotations

from datetime import date, timedelta

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import select

from polaris.api.deps import DbSession, Inference, build_meta
from polaris.api.schemas import AdvisoryOut, BriefingRequest, BriefingResponse
from polaris.db.models import Advisory
from polaris.services import llm
from polaris.services.advisory import entrapment_warning

router = APIRouter(prefix="/advisories", tags=["advisories"])


@router.get("", response_model=list[AdvisoryOut],
            summary="Stored advisories")
def list_advisories(
    db: DbSession,
    severity: str | None = Query(None,
                                 description="Filter: info | caution | warning | critical"),
    limit: int = Query(100, ge=1, le=500),
) -> list[AdvisoryOut]:
    """Advisories persisted alongside saved routes.

    Advisories are generated per request by `POST /routes/optimize`; they are
    only stored when that request sets `persist=true`.
    """
    stmt = select(Advisory).order_by(Advisory.created_at.desc()).limit(limit)
    if severity:
        stmt = stmt.where(Advisory.severity == severity)
    return [
        AdvisoryOut(
            advisory_id=row.advisory_id, code=row.code, severity=row.severity.value,
            title=row.title, message=row.message, lat=row.lat, lon=row.lon,
            evidence=row.evidence or {}, generated_by=row.generated_by,
        )
        for row in db.scalars(stmt).all()
    ]


@router.get("/entrapment", response_model=list[AdvisoryOut],
            summary="Ice-closure risk at a position")
def entrapment(
    service: Inference,
    lat: float = Query(..., ge=-90, le=-40),
    lon: float = Query(..., ge=-180, le=180),
    init_date: date | None = Query(None),
    lead_days: list[int] = Query([2, 4, 7],
                                 description="Lead days to test for closure."),
) -> list[AdvisoryOut]:
    """Check whether ice is forecast to close in around a stationary vessel.

    This is the Akademik Shokalskiy mechanism: the danger is not ice the
    vessel sails into, it is ice that compacts around it while it sits.
    The check therefore looks at the forecast *change* in the surrounding
    concentration, not its absolute value.
    """
    store = service.store
    result = service.forecast(init_date)
    index = store.nearest_index(result.init_date)
    now = store.sic(index)

    out: list[AdvisoryOut] = []
    for lead in sorted({max(1, min(int(d), result.horizon)) for d in lead_days}):
        warning = entrapment_warning(now, result.at_lead(lead), lat, lon)
        if warning is None:
            continue
        payload = warning.as_dict()
        payload["evidence"]["lead_day"] = lead
        payload["evidence"]["valid_date"] = result.lead_date(lead).isoformat()
        out.append(AdvisoryOut(**payload))

    if not out:
        return []
    return out


@router.post("/brief", response_model=BriefingResponse,
             summary="Natural-language briefing from existing advisories")
def brief(payload: BriefingRequest) -> BriefingResponse:
    """Reword already-computed advisories into a short watch briefing.

    The LLM never sees the raw data and never produces a number of its own:
    the generated text is rejected and replaced by the deterministic
    concatenation if it contains any figure absent from the supplied
    advisories. `generated_by` tells you which you got, and `deterministic`
    says whether the text is reproducible.

    Requires ENABLE_LLM_BRIEFING=true and GROQ_API_KEY. Without them the
    endpoint still works and returns the rule-based text.
    """
    advisories = [a.model_dump() for a in payload.advisories]
    result = llm.generate_briefing(advisories)
    return BriefingResponse(
        text=result.text, generated_by=result.generated_by, model=result.model,
        deterministic=result.deterministic, fallback_reason=result.fallback_reason,
        source_advisory_ids=[a["advisory_id"] for a in advisories],
    )


@router.get("/brief/status", summary="Whether the LLM briefing layer is available")
def brief_status() -> dict:
    return llm.health()
