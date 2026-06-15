from __future__ import annotations

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.models.face_quality import FaceQualityScorer
from app.utils.alignment import norm_crop

router = APIRouter(prefix="/search", tags=["search"])


@router.post("/face")
async def search_face(request: Request, file: UploadFile = File(...), threshold: float = 0.5):
    content = await file.read()
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image")
    settings = request.app.state.settings
    backend = request.app.state.backend
    recognizer = request.app.state.recognizer
    qdrant = request.app.state.qdrant
    quality = FaceQualityScorer(settings.min_face_size)
    detections = backend.detect(image)
    if not detections:
        return {"matches": []}
    detection = max(detections, key=lambda det: det.det_score * max(det.width, 1.0) * max(det.height, 1.0))
    q = quality.score(image, detection.bbox, detection.landmarks_5, detection.det_score)
    aligned = norm_crop(image, detection.landmarks_5, detection.bbox, image_size=112)
    embedding = recognizer.embed_aligned(aligned)
    if embedding is None:
        embedding = detection.embedding
    if embedding is None:
        raise HTTPException(status_code=422, detail="Could not extract embedding")
    results = qdrant.search(embedding, top_k=5)
    return {
        "quality_score": q.quality_score,
        "matches": [
            {
                "person_id": item.person_id,
                "person_code": item.person_code,
                "name": item.person_name,
                "similarity": item.similarity,
                "image_path": item.payload.get("image_path"),
                "payload": item.payload,
            }
            for item in results
            if item.similarity >= threshold
        ],
    }
