from datetime import datetime, timezone

import numpy as np

from app.models.face_detector import FaceDetection
from app.tracking.iou_tracker import IouTracker, iou


def test_iou_overlap_and_no_overlap():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    value = iou([0, 0, 10, 10], [5, 5, 15, 15])
    assert 0.14 < value < 0.15


def test_tracker_keeps_two_faces_separate():
    tracker = IouTracker(iou_threshold=0.3, max_missed_frames=2)
    ts = datetime.now(timezone.utc)
    detections = [
        FaceDetection(np.array([0, 0, 50, 50], dtype=np.float32), 0.9),
        FaceDetection(np.array([200, 0, 250, 50], dtype=np.float32), 0.9),
    ]
    update = tracker.update(detections, frame_index=1, timestamp=ts)
    assert len(update.created) == 2
    assert [track.track_id for track in tracker.active_tracks] == [1, 2]

    detections2 = [
        FaceDetection(np.array([3, 0, 53, 50], dtype=np.float32), 0.9),
        FaceDetection(np.array([203, 0, 253, 50], dtype=np.float32), 0.9),
    ]
    update2 = tracker.update(detections2, frame_index=2, timestamp=ts)
    assert len(update2.created) == 0
    assert len(update2.matched) == 2
    assert [track.track_id for track in tracker.active_tracks] == [1, 2]
