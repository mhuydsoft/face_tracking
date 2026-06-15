from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from app.config import Settings
from app.models.face_detector import FaceDetection

LOGGER = logging.getLogger(__name__)


class InsightFaceBackend:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.app: Any | None = None
        self.recognition_model: Any | None = None
        self.providers: list[str] = []

    @property
    def ctx_id(self) -> int:
        return self.settings.gpu_ctx_id if self.settings.use_gpu else -1

    def load(self) -> None:
        try:
            import onnxruntime as ort
            self.providers = list(ort.get_available_providers())
            LOGGER.info("ONNXRuntime available providers: %s", self.providers)
            if self.settings.use_gpu and "CUDAExecutionProvider" not in self.providers:
                LOGGER.warning("USE_GPU=true but CUDAExecutionProvider is unavailable; InsightFace will fall back to CPU")
        except Exception as exc:  # pragma: no cover - environment dependent
            LOGGER.warning("Could not inspect ONNXRuntime providers: %s", exc)
            self.providers = []

        try:
            from insightface.app import FaceAnalysis
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("insightface is not installed. Run `pip install -r requirements.txt`.") from exc

        LOGGER.info(
            "Loading InsightFace pack name=%s root=%s",
            self.settings.insightface_model_name,
            self.settings.insightface_root,
        )
        try:
            self.app = FaceAnalysis(
                name=self.settings.insightface_model_name,
                root=self.settings.insightface_root,
                allowed_modules=["detection", "recognition"],
            )
        except TypeError:
            self.app = FaceAnalysis(name=self.settings.insightface_model_name, root=self.settings.insightface_root)
        except Exception:
            LOGGER.warning("allowed_modules load failed; loading full model pack", exc_info=True)
            self.app = FaceAnalysis(name=self.settings.insightface_model_name, root=self.settings.insightface_root)

        try:
            self.app.prepare(ctx_id=self.ctx_id, det_size=(self.settings.det_size, self.settings.det_size))
        except Exception:
            if self.ctx_id != -1:
                LOGGER.warning("GPU prepare failed; falling back to CPU", exc_info=True)
                self.app.prepare(ctx_id=-1, det_size=(self.settings.det_size, self.settings.det_size))
            else:
                raise
        self.recognition_model = getattr(self.app, "models", {}).get("recognition")
        LOGGER.info("InsightFace loaded. Recognition model available=%s", self.recognition_model is not None)

    def detect(self, frame: np.ndarray) -> list[FaceDetection]:
        if self.app is None:
            self.load()
        assert self.app is not None
        faces = self.app.get(frame)
        detections: list[FaceDetection] = []
        for face in faces:
            bbox = np.asarray(getattr(face, "bbox", []), dtype=np.float32)
            if bbox.shape[0] != 4:
                continue
            det_score = float(getattr(face, "det_score", 1.0))
            if det_score < self.settings.detection_threshold:
                continue
            kps = getattr(face, "kps", None)
            landmarks = np.asarray(kps, dtype=np.float32) if kps is not None else None
            embedding = getattr(face, "normed_embedding", None)
            if embedding is not None:
                embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
            detections.append(FaceDetection(bbox=bbox, det_score=det_score, landmarks_5=landmarks, embedding=embedding))
        return detections


def inspect_model_pack(model_dir: str | Path, use_gpu: bool = False) -> list[dict[str, Any]]:
    model_dir = Path(model_dir)
    rows: list[dict[str, Any]] = []
    try:
        import onnxruntime as ort
    except Exception as exc:  # pragma: no cover - environment dependent
        return [{"error": f"onnxruntime not installed: {exc}"}]
    available = list(ort.get_available_providers())
    providers = ["CPUExecutionProvider"]
    if use_gpu and "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    for path in sorted(model_dir.glob("*.onnx")):
        try:
            session = ort.InferenceSession(str(path), providers=providers)
            rows.append(
                {
                    "file": str(path),
                    "inputs": [{"name": i.name, "shape": i.shape, "type": i.type} for i in session.get_inputs()],
                    "outputs": [{"name": o.name, "shape": o.shape, "type": o.type} for o in session.get_outputs()],
                    "providers": list(session.get_providers()),
                }
            )
        except Exception as exc:
            rows.append({"file": str(path), "error": str(exc)})
    return rows
