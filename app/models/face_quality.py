from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.models.pose_estimator import PoseEstimator
from app.utils.image_utils import crop_bbox


@dataclass
class QualityResult:
    quality_score: float
    size_score: float
    sharpness_score: float
    brightness_score: float
    detection_score: float
    landmark_score: float
    pose_score: float

    def as_dict(self) -> dict[str, float]:
        return {
            "quality_score": self.quality_score,
            "size_score": self.size_score,
            "sharpness_score": self.sharpness_score,
            "brightness_score": self.brightness_score,
            "detection_score": self.detection_score,
            "landmark_score": self.landmark_score,
            "pose_score": self.pose_score,
        }


class FaceQualityScorer:
    def __init__(self, min_face_size: int = 50, pose_estimator: PoseEstimator | None = None) -> None:
        self.min_face_size = min_face_size
        self.pose_estimator = pose_estimator or PoseEstimator()

    def score(
        self,
        frame: np.ndarray,
        bbox: np.ndarray,
        landmarks_5: np.ndarray | None,
        det_score: float,
    ) -> QualityResult:
        bbox = np.asarray(bbox, dtype=np.float32)
        crop = crop_bbox(frame, bbox)
        size_score = self._size_score(bbox)
        sharpness_score = self._sharpness_score(crop)
        brightness_score = self._brightness_score(crop)
        detection_score = float(np.clip(det_score, 0.0, 1.0))
        landmark_score = self._landmark_score(bbox, landmarks_5)
        pose_score = self.pose_estimator.estimate_frontal_score(bbox, landmarks_5)

        quality = (
            0.30 * size_score
            + 0.25 * pose_score
            + 0.20 * sharpness_score
            + 0.10 * brightness_score
            + 0.10 * detection_score
            + 0.05 * landmark_score
        )
        return QualityResult(
            quality_score=float(np.clip(quality, 0.0, 1.0)),
            size_score=size_score,
            sharpness_score=sharpness_score,
            brightness_score=brightness_score,
            detection_score=detection_score,
            landmark_score=landmark_score,
            pose_score=pose_score,
        )

    def _size_score(self, bbox: np.ndarray) -> float:
        side = min(float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1]))
        if side < 40:
            return 0.0
        if side < 80:
            return float((side - 40.0) / 40.0 * 0.7)
        if side < 100:
            return float(0.7 + (side - 80.0) / 20.0 * 0.3)
        return 1.0

    def _sharpness_score(self, crop: np.ndarray) -> float:
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < 8:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return float(np.clip(variance / 250.0, 0.0, 1.0))

    def _brightness_score(self, crop: np.ndarray) -> float:
        if crop is None or crop.size == 0:
            return 0.0
        mean = float(np.mean(crop))
        if 80.0 <= mean <= 180.0:
            return 1.0
        if mean < 80.0:
            return float(np.clip(mean / 80.0, 0.0, 1.0))
        return float(np.clip((255.0 - mean) / 75.0, 0.0, 1.0))

    def _landmark_score(self, bbox: np.ndarray, landmarks_5: np.ndarray | None) -> float:
        if landmarks_5 is None:
            return 0.4
        landmarks = np.asarray(landmarks_5, dtype=np.float32)
        if landmarks.shape != (5, 2):
            return 0.2
        x1, y1, x2, y2 = bbox.astype(np.float32)
        width = max(float(x2 - x1), 1.0)
        height = max(float(y2 - y1), 1.0)
        inside = np.logical_and.reduce(
            [
                landmarks[:, 0] >= x1,
                landmarks[:, 0] <= x2,
                landmarks[:, 1] >= y1,
                landmarks[:, 1] <= y2,
            ]
        )
        inside_score = float(np.mean(inside.astype(np.float32)))
        left_eye, right_eye, nose, left_mouth, right_mouth = landmarks
        eye_distance = float(np.linalg.norm(right_eye - left_eye))
        mouth_distance = float(np.linalg.norm(right_mouth - left_mouth))
        eye_ratio = eye_distance / width
        mouth_ratio = mouth_distance / width
        eye_score = 1.0 if 0.20 <= eye_ratio <= 0.55 else max(0.0, 1.0 - abs(eye_ratio - 0.35) / 0.35)
        mouth_score = 1.0 if 0.15 <= mouth_ratio <= 0.60 else max(0.0, 1.0 - abs(mouth_ratio - 0.35) / 0.35)
        vertical_order = 1.0 if (left_eye[1] < nose[1] < left_mouth[1] + 0.25 * height) else 0.3
        collapsed = 0.0 if eye_distance < 2.0 or mouth_distance < 2.0 else 1.0
        return float(np.clip(0.45 * inside_score + 0.20 * eye_score + 0.15 * mouth_score + 0.10 * vertical_order + 0.10 * collapsed, 0.0, 1.0))
