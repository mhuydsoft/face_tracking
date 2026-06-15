from __future__ import annotations

from fastapi import FastAPI

from app.config import load_settings
from app.models.face_recognizer import FaceRecognizer, OnnxFaceRecognizer
from app.models.insightface_backend import InsightFaceBackend
from app.storage.qdrant_store import QdrantStore
from app.storage.repository import Repository
from app.utils.logging_utils import setup_logging

from . import routes_events, routes_persons, routes_process, routes_search


app = FastAPI(title="Face CCTV POC", version="0.1.0")


@app.on_event("startup")
def startup() -> None:
    settings = load_settings()
    setup_logging(settings.logs_dir)
    app.state.settings = settings
    app.state.repository = Repository(settings)
    app.state.qdrant = QdrantStore(settings)
    app.state.backend = InsightFaceBackend(settings)
    app.state.recognizer = FaceRecognizer(
        app.state.backend,
        OnnxFaceRecognizer(settings.model_pack_dir / "glintr100.onnx", use_gpu=settings.use_gpu),
    )


@app.get("/health")
def health() -> dict[str, str]:
    repository = app.state.repository
    qdrant = app.state.qdrant
    return {
        "status": "ok",
        "database": repository.health(),
        "qdrant": qdrant.health(),
    }


app.include_router(routes_persons.router)
app.include_router(routes_events.router)
app.include_router(routes_search.router)
app.include_router(routes_process.router)
