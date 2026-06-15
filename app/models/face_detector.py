from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class FaceDetection:
    bbox: np.ndarray
    det_score: float
    landmarks_5: np.ndarray | None = None
    embedding: np.ndarray | None = None
    quality_result: Any | None = None
    reject_reason: str | None = None

    @property
    def width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return float(self.bbox[3] - self.bbox[1])
