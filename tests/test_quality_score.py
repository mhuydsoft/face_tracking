import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from app.models.face_quality import FaceQualityScorer


def test_quality_score_returns_components_in_range():
    image = np.full((200, 200, 3), 120, dtype=np.uint8)
    cv2.rectangle(image, (50, 50), (150, 150), (180, 180, 180), -1)
    bbox = np.array([50, 50, 150, 150], dtype=np.float32)
    landmarks = np.array(
        [
            [78, 88],
            [122, 88],
            [100, 108],
            [82, 130],
            [118, 130],
        ],
        dtype=np.float32,
    )
    result = FaceQualityScorer(min_face_size=50).score(image, bbox, landmarks, 0.9)
    values = result.as_dict()
    assert set(values) == {
        "quality_score",
        "size_score",
        "sharpness_score",
        "brightness_score",
        "detection_score",
        "landmark_score",
        "pose_score",
    }
    assert all(0.0 <= value <= 1.0 for value in values.values())
    assert result.size_score == 1.0
    assert result.brightness_score == 1.0


def test_small_face_scores_low_for_size():
    image = np.full((80, 80, 3), 120, dtype=np.uint8)
    bbox = np.array([10, 10, 35, 35], dtype=np.float32)
    result = FaceQualityScorer(min_face_size=50).score(image, bbox, None, 0.9)
    assert result.size_score == 0.0
