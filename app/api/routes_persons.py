from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.api.schemas import PersonUpdate

router = APIRouter(prefix="/persons", tags=["persons"])


@router.get("")
def list_persons(request: Request, person_type: str | None = None, limit: int = 200):
    return request.app.state.repository.list_persons(person_type=person_type, limit=limit)


@router.patch("/{person_id}")
def update_person(person_id: str, body: PersonUpdate, request: Request):
    if hasattr(body, "model_dump"):
        fields = body.model_dump(exclude_unset=True)
    else:
        fields = body.dict(exclude_unset=True)
    updated = request.app.state.repository.update_person(person_id, fields)
    if updated is None:
        raise HTTPException(status_code=404, detail="Person not found or database unavailable")
    return updated
