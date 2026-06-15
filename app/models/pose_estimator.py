from __future__ import annotations

import numpy as np


class PoseEstimator:
    """Optional pose estimator placeholder with a robust 5-landmark fallback.

    The antelopev2 pack may contain 3D/106-point landmark models, but InsightFace
    versions expose those modules differently. The POC therefore keeps this
    class small and lets FaceQualityScorer use the 5-point landmarks when the
    optional models are not available.
    """

    def estimate_frontal_score(self, bbox: np.ndarray, landmarks_5: np.ndarray | None) -> float:
        if landmarks_5 is None:
            return 0.5
        landmarks = np.asarray(landmarks_5, dtype=np.float32)
        if landmarks.shape != (5, 2):
            return 0.5

        x1, y1, x2, y2 = bbox.astype(np.float32)
        width = max(float(x2 - x1), 1.0)
        left_eye, right_eye, nose, left_mouth, right_mouth = landmarks

        eye_vec = right_eye - left_eye
        roll = abs(float(np.degrees(np.arctan2(eye_vec[1], eye_vec[0]))))
        roll_score = max(0.0, 1.0 - roll / 35.0)

        eye_center = (left_eye + right_eye) * 0.5
        nose_offset = abs(float(nose[0] - eye_center[0])) / width
        nose_score = max(0.0, 1.0 - nose_offset / 0.18)

        mouth_center = (left_mouth + right_mouth) * 0.5
        mouth_offset = abs(float(mouth_center[0] - nose[0])) / width
        mouth_score = max(0.0, 1.0 - mouth_offset / 0.20)

        eye_distance = float(np.linalg.norm(eye_vec))
        eye_ratio = eye_distance / width
        eye_score = max(0.0, min(1.0, (eye_ratio - 0.20) / 0.25))

        return float(np.clip(0.35 * roll_score + 0.30 * nose_score + 0.20 * mouth_score + 0.15 * eye_score, 0.0, 1.0))
