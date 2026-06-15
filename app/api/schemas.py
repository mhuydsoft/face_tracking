from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class PersonUpdate(BaseModel):
    name: str | None = None
    person_type: str | None = None
    group_type: str | None = None
    status: str | None = None


class ProcessVideoRequest(BaseModel):
    video_path: str
    camera_id: str
    camera_name: str | None = None
    site_name: str | None = None
    preset: str = "balanced"
    save_output: bool = True
    output_path: str | None = None


class ProcessVideoResponse(BaseModel):
    frames_read: int
    frames_processed: int
    output_path: str | None


class SearchMatch(BaseModel):
    person_id: str | None
    person_code: str | None
    name: str | None
    similarity: float
    image_path: str | None = None
    payload: dict[str, Any] = {}
