from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np


@dataclass
class DrawTrack:
    track_code: str
    bbox: np.ndarray
    label: str
    quality: float | None = None
    similarity: float | None = None
    missed_frames: int = 0


def _color_for_label(label: str) -> tuple[int, int, int]:
    if "LOW_QUALITY" in label:
        return (0, 165, 255)
    if "UNKNOWN" in label:
        return (0, 255, 255)
    if "checking" in label:
        return (255, 190, 0)
    return (40, 220, 40)


class FpsMeter:
    def __init__(self, alpha: float = 0.9) -> None:
        self.alpha = alpha
        self.last_time = time.perf_counter()
        self.fps: float = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        dt = max(now - self.last_time, 1e-6)
        instant = 1.0 / dt
        self.fps = instant if self.fps == 0.0 else self.alpha * self.fps + (1.0 - self.alpha) * instant
        self.last_time = now
        return self.fps


def draw_tracks(
    frame: np.ndarray,
    tracks: Iterable[DrawTrack],
    camera_id: str,
    fps: float | None = None,
    latency_ms: float | None = None,
    roi_polygon: list[list[int]] | None = None,
) -> np.ndarray:
    out = frame.copy()
    if roi_polygon:
        points = np.asarray(roi_polygon, dtype=np.int32)
        cv2.polylines(out, [points], isClosed=True, color=(80, 220, 255), thickness=2)
        cv2.putText(out, "ROI", tuple(points[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 220, 255), 2, cv2.LINE_AA)
    for track in tracks:
        if track.missed_frames > 0:
            continue
        x1, y1, x2, y2 = [int(round(float(v))) for v in track.bbox]
        color = _color_for_label(track.label)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        parts = [track.track_code, track.label]
        if track.similarity is not None:
            parts.append(f"{track.similarity:.2f}")
        text = " ".join(parts)
        q_text = f"q={track.quality:.2f}" if track.quality is not None else ""
        y_text = max(20, y1 - 8)
        cv2.rectangle(out, (x1, y_text - 18), (min(out.shape[1] - 1, x1 + max(180, 9 * len(text))), y_text + 5), color, -1)
        cv2.putText(out, text, (x1 + 4, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        if q_text:
            cv2.putText(out, q_text, (x1, min(out.shape[0] - 5, y2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    overlay = camera_id
    if fps is not None:
        overlay += f" FPS {fps:.1f}"
    if latency_ms is not None:
        overlay += f" latency {latency_ms:.0f}ms"
    cv2.putText(out, overlay, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, overlay, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 1, cv2.LINE_AA)
    return out
