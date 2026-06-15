from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, HTTPException, Request

router = APIRouter(tags=["events"])


@router.get("/events")
def list_events(
    request: Request,
    camera_id: str | None = None,
    person_id: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    limit: int = 100,
):
    return request.app.state.repository.list_events(
        camera_code_or_id=camera_id,
        person_id=person_id,
        start_time=_parse_dt(start_time),
        end_time=_parse_dt(end_time),
        limit=limit,
    )


@router.get("/tracks/{track_id}")
def get_track(track_id: str, request: Request):
    detail = request.app.state.repository.get_track_detail(track_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Track not found or database unavailable")
    return detail


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))
