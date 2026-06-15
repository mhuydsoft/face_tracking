from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from app.utils.alignment import l2_normalize

LOGGER = logging.getLogger(__name__)


class OnnxFaceRecognizer:
    def __init__(self, model_path: str | Path, use_gpu: bool = False) -> None:
        self.model_path = Path(model_path)
        self.session = None
        self.input_name: str | None = None
        self.output_name: str | None = None
        self.providers: list[str] = []
        self._load(use_gpu=use_gpu)

    def _load(self, use_gpu: bool) -> None:
        try:
            import onnxruntime as ort
        except Exception as exc:  # pragma: no cover - environment dependent
            LOGGER.warning("onnxruntime is not installed; direct recognizer disabled: %s", exc)
            return
        if not self.model_path.exists():
            LOGGER.warning("Recognition model not found: %s", self.model_path)
            return
        available = ort.get_available_providers()
        providers = ["CPUExecutionProvider"]
        if use_gpu and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif use_gpu:
            LOGGER.warning("USE_GPU=true but CUDAExecutionProvider is unavailable. providers=%s", available)
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.providers = list(self.session.get_providers())
        LOGGER.info("Loaded ONNX recognizer %s providers=%s", self.model_path, self.providers)

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray | None:
        if self.session is None or self.input_name is None or self.output_name is None:
            return None
        image = cv2.resize(aligned_bgr, (112, 112), interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=1.0 / 127.5,
            size=(112, 112),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        output = self.session.run([self.output_name], {self.input_name: blob})[0]
        return l2_normalize(np.asarray(output).reshape(-1))


class FaceRecognizer:
    def __init__(self, backend: object | None = None, direct_recognizer: OnnxFaceRecognizer | None = None) -> None:
        self.backend = backend
        self.direct_recognizer = direct_recognizer

    def embed_aligned(self, aligned_bgr: np.ndarray) -> np.ndarray | None:
        model = getattr(self.backend, "recognition_model", None)
        if model is not None:
            for method_name in ("get_feat", "get_embedding"):
                method = getattr(model, method_name, None)
                if method is None:
                    continue
                try:
                    emb = method(aligned_bgr)
                    return l2_normalize(np.asarray(emb).reshape(-1))
                except Exception:
                    LOGGER.debug("InsightFace recognition method %s failed", method_name, exc_info=True)
        if self.direct_recognizer is not None:
            return self.direct_recognizer.embed(aligned_bgr)
        return None
