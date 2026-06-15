from __future__ import annotations

import cv2
import numpy as np

from app.utils.image_utils import crop_bbox


ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def estimate_norm(landmark: np.ndarray, image_size: int = 112) -> np.ndarray | None:
    landmark = np.asarray(landmark, dtype=np.float32)
    if landmark.shape != (5, 2):
        return None
    dst = ARCFACE_DST.copy()
    if image_size != 112:
        dst *= float(image_size) / 112.0
    matrix, _ = cv2.estimateAffinePartial2D(landmark, dst, method=cv2.LMEDS)
    return matrix


def norm_crop(
    image: np.ndarray,
    landmark: np.ndarray | None,
    bbox: np.ndarray | list[float] | None = None,
    image_size: int = 112,
) -> np.ndarray:
    matrix = estimate_norm(landmark, image_size=image_size) if landmark is not None else None
    if matrix is not None:
        return cv2.warpAffine(image, matrix, (image_size, image_size), borderValue=0.0)
    if bbox is not None:
        crop = crop_bbox(image, bbox)
        return cv2.resize(crop, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)


def l2_normalize(vector: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm < eps:
        return vector
    return vector / norm


def mean_embedding(embeddings: list[np.ndarray]) -> np.ndarray | None:
    valid = [np.asarray(e, dtype=np.float32).reshape(-1) for e in embeddings if e is not None]
    if not valid:
        return None
    return l2_normalize(np.mean(np.stack(valid, axis=0), axis=0))
