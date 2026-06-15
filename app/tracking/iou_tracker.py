from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from app.models.face_detector import FaceDetection
from app.tracking.track import Track


def iou(box_a: np.ndarray | list[float], box_b: np.ndarray | list[float]) -> float:
    a = np.asarray(box_a, dtype=np.float32)
    b = np.asarray(box_b, dtype=np.float32)
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def normalized_center_distance(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ax = (box_a[0] + box_a[2]) * 0.5
    ay = (box_a[1] + box_a[3]) * 0.5
    bx = (box_b[0] + box_b[2]) * 0.5
    by = (box_b[1] + box_b[3]) * 0.5
    dist = float(np.linalg.norm(np.array([ax - bx, ay - by], dtype=np.float32)))
    scale = max(float(box_a[2] - box_a[0]), float(box_a[3] - box_a[1]), float(box_b[2] - box_b[0]), float(box_b[3] - box_b[1]), 1.0)
    return min(1.0, dist / (2.0 * scale))


@dataclass
class TrackerUpdate:
    matched: list[tuple[Track, FaceDetection]]
    created: list[Track]
    finalized: list[Track]
    active: list[Track]


class IouTracker:
    def __init__(self, iou_threshold: float = 0.3, max_missed_frames: int = 20) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self.active_tracks: list[Track] = []
        self.next_id = 1

    def update(self, detections: list[FaceDetection], frame_index: int, timestamp: datetime) -> TrackerUpdate:
        if not self.active_tracks:
            created = [self._new_track(det, frame_index, timestamp) for det in detections]
            self.active_tracks.extend(created)
            return TrackerUpdate(matched=[(t, t.last_detection) for t in created if t.last_detection], created=created, finalized=[], active=list(self.active_tracks))

        matches, unmatched_tracks, unmatched_dets = self._match(detections)
        matched_pairs: list[tuple[Track, FaceDetection]] = []
        for track_idx, det_idx in matches:
            track = self.active_tracks[track_idx]
            detection = detections[det_idx]
            track.update_detection(detection, frame_index, timestamp)
            matched_pairs.append((track, detection))

        finalized: list[Track] = []
        for track_idx in unmatched_tracks:
            track = self.active_tracks[track_idx]
            track.mark_missed()
            if track.missed_frames > self.max_missed_frames:
                finalized.append(track)

        created = [self._new_track(detections[det_idx], frame_index, timestamp) for det_idx in unmatched_dets]
        finalized_ids = {id(track) for track in finalized}
        self.active_tracks = [track for track in self.active_tracks if id(track) not in finalized_ids]
        self.active_tracks.extend(created)
        matched_pairs.extend((track, track.last_detection) for track in created if track.last_detection is not None)
        return TrackerUpdate(matched=matched_pairs, created=created, finalized=finalized, active=list(self.active_tracks))

    def finalize_all(self) -> list[Track]:
        finalized = list(self.active_tracks)
        self.active_tracks.clear()
        return finalized

    def _new_track(self, detection: FaceDetection, frame_index: int, timestamp: datetime) -> Track:
        track = Track(
            track_id=self.next_id,
            bbox=detection.bbox,
            start_frame=frame_index,
            last_seen_frame=frame_index,
            end_frame=frame_index,
            start_time=timestamp,
            end_time=timestamp,
            last_detection=detection,
        )
        self.next_id += 1
        return track

    def _cost(self, track: Track, detection: FaceDetection) -> float:
        overlap = iou(track.bbox, detection.bbox)
        center = normalized_center_distance(track.bbox, detection.bbox)
        return 0.7 * (1.0 - overlap) + 0.3 * center

    def _match(self, detections: list[FaceDetection]) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not detections:
            return [], list(range(len(self.active_tracks))), []

        cost = np.zeros((len(self.active_tracks), len(detections)), dtype=np.float32)
        overlaps = np.zeros_like(cost)
        for ti, track in enumerate(self.active_tracks):
            for di, detection in enumerate(detections):
                cost[ti, di] = self._cost(track, detection)
                overlaps[ti, di] = iou(track.bbox, detection.bbox)

        try:
            from scipy.optimize import linear_sum_assignment

            row_ind, col_ind = linear_sum_assignment(cost)
            raw_pairs = list(zip(row_ind.tolist(), col_ind.tolist()))
        except Exception:
            raw_pairs = self._greedy_pairs(cost)

        matches: list[tuple[int, int]] = []
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        for ti, di in raw_pairs:
            if overlaps[ti, di] < self.iou_threshold and normalized_center_distance(self.active_tracks[ti].bbox, detections[di].bbox) > 0.45:
                continue
            if cost[ti, di] > 0.85:
                continue
            matches.append((ti, di))
            used_tracks.add(ti)
            used_dets.add(di)

        unmatched_tracks = [idx for idx in range(len(self.active_tracks)) if idx not in used_tracks]
        unmatched_dets = [idx for idx in range(len(detections)) if idx not in used_dets]
        return matches, unmatched_tracks, unmatched_dets

    def _greedy_pairs(self, cost: np.ndarray) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        flat = sorted((float(cost[ti, di]), ti, di) for ti in range(cost.shape[0]) for di in range(cost.shape[1]))
        for _, ti, di in flat:
            if ti in used_tracks or di in used_dets:
                continue
            pairs.append((ti, di))
            used_tracks.add(ti)
            used_dets.add(di)
        return pairs
