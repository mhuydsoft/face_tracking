from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from app.models.face_detector import FaceDetection

@dataclass
class BestCapture:
    frame_index: int
    timestamp: datetime
    bbox: np.ndarray
    det_score: float
    quality: dict[str, float]
    crop_path: str | None = None
    aligned_path: str | None = None
    embedding: np.ndarray | None = None
    capture_id: str | None = None


@dataclass
class Track:
    track_id: int
    bbox: np.ndarray
    start_frame: int
    start_time: datetime
    last_seen_frame: int
    end_frame: int
    end_time: datetime
    hits: int = 1
    missed_frames: int = 0
    db_id: str | None = None
    best_captures: list[BestCapture] = field(default_factory=list)
    identity_state: str = "CHECKING"
    confirmed_person_id: str | None = None
    confirmed_label: str = "checking..."
    confirmed_similarity: float | None = None
    candidate_match_history: list[str] = field(default_factory=list)
    last_recognition_frame: int = -1
    last_detection: FaceDetection | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def code(self) -> str:
        return f"Track_{self.track_id:03d}"

    @property
    def label(self) -> str:
        if self.identity_state == "LOW_QUALITY":
            return "LOW_QUALITY"
        return self.confirmed_label or "checking..."

    @property
    def best_quality(self) -> float | None:
        if not self.best_captures:
            return None
        return max(c.quality.get("quality_score", 0.0) for c in self.best_captures)

    @property
    def mean_quality(self) -> float:
        if not self.best_captures:
            return 0.0
        return float(np.mean([c.quality.get("quality_score", 0.0) for c in self.best_captures]))

    def update_detection(self, detection: FaceDetection, frame_index: int, timestamp: datetime) -> None:
        self.bbox = detection.bbox
        self.last_seen_frame = frame_index
        self.end_frame = frame_index
        self.end_time = timestamp
        self.hits += 1
        self.missed_frames = 0
        self.last_detection = detection

    def mark_missed(self) -> None:
        self.missed_frames += 1

    def add_capture(self, capture: BestCapture, top_k: int) -> None:
        self.best_captures.append(capture)
        self.best_captures.sort(key=lambda c: c.quality.get("quality_score", 0.0), reverse=True)
        del self.best_captures[top_k:]

    def good_embeddings(self, min_quality: float) -> list[np.ndarray]:
        embeddings = []
        for capture in self.best_captures:
            if capture.embedding is None:
                continue
            if capture.quality.get("quality_score", 0.0) >= min_quality:
                embeddings.append(capture.embedding)
        return embeddings

    def mean_embedding(self, min_quality: float) -> np.ndarray | None:
        embeddings = self.good_embeddings(min_quality)
        if not embeddings:
            return None
        mean = np.mean(np.stack(embeddings, axis=0), axis=0)
        norm = float(np.linalg.norm(mean))
        if norm <= 1e-12:
            return mean
        return mean / norm

    def update_candidate_history(self, candidate_id: str, max_len: int) -> int:
        self.candidate_match_history.append(candidate_id)
        del self.candidate_match_history[:-max_len]
        return sum(1 for value in self.candidate_match_history if value == candidate_id)

    def set_identity(self, person_id: str | None, label: str, similarity: float | None, state: str) -> None:
        self.confirmed_person_id = person_id
        self.confirmed_label = label
        self.confirmed_similarity = similarity
        self.identity_state = state
