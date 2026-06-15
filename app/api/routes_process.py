from __future__ import annotations

from fastapi import APIRouter

from app.api.schemas import ProcessVideoRequest, ProcessVideoResponse
from app.config import load_settings
from app.pipeline.video_runner import VideoRunner

router = APIRouter(prefix="/process", tags=["process"])


@router.post("/video", response_model=ProcessVideoResponse)
def process_video(body: ProcessVideoRequest):
    settings = load_settings(preset=body.preset)
    output_path = body.output_path if body.save_output else None
    result = VideoRunner(settings).run(
        input_path=body.video_path,
        camera_id=body.camera_id,
        camera_name=body.camera_name,
        site_name=body.site_name,
        output_path=output_path,
        display=False,
    )
    return ProcessVideoResponse(**result.__dict__)
