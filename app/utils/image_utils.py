from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def clip_bbox(bbox: np.ndarray | list[float], image_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    h, w = image_shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w))
    y2 = max(0, min(y2, h))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
    return x1, y1, x2, y2


def crop_bbox(image: np.ndarray, bbox: np.ndarray | list[float]) -> np.ndarray:
    x1, y1, x2, y2 = clip_bbox(bbox, image.shape)
    return image[y1:y2, x1:x2].copy()


def safe_imwrite(path: str | Path, image: np.ndarray) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if image is None or image.size == 0:
        raise ValueError(f"Cannot write empty image to {path}")
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise IOError(f"Failed to write image to {path}")
    return str(path)


def resize_keep_aspect(image: np.ndarray, max_size: Tuple[int, int]) -> np.ndarray:
    max_w, max_h = max_size
    h, w = image.shape[:2]
    scale = min(max_w / max(w, 1), max_h / max(h, 1), 1.0)
    if scale == 1.0:
        return image
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
