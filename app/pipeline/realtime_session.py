from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.config import Settings
from app.pipeline.face_pipeline import FacePipeline
from app.pipeline.frame_source import RealtimeCameraSource

LOGGER = logging.getLogger(__name__)


@dataclass
class RealtimeSnapshot:
    frame: np.ndarray | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    detail: str = ""
    frame_index: int = -1
    processed_frames: int = 0
    displayed_frames: int = 0
    dropped_frames: int = 0
    last_error: str | None = None
    source_opened: bool = False
    running: bool = False


class StreamlitRealtimeSession:
    def __init__(
        self,
        settings: Settings,
        source: int | str,
        camera_id: str,
        camera_name: str,
        site_name: str = "Streamlit Demo",
        process_every: int = 1,
    ) -> None:
        self.settings = settings
        self.source = source
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.site_name = site_name
        self.process_every = max(1, process_every)
        self.frame_source = RealtimeCameraSource(source)
        self.pipeline: FacePipeline | None = None
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.lock = threading.Lock()
        self.snapshot = RealtimeSnapshot(running=False)
        self.last_seen_frame = -1
        self.last_processed_source_frame = -1

    def start(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        self.stop_event.clear()
        self._update(running=True, last_error=None)
        self.frame_source.start()
        self.worker = threading.Thread(target=self._loop, name="StreamlitRealtimeSession", daemon=True)
        self.worker.start()
        LOGGER.info("Streamlit realtime session started source=%s camera=%s", self.source, self.camera_id)

    def stop(self) -> None:
        self.stop_event.set()
        if self.worker is not None:
            self.worker.join(timeout=5.0)
        self.frame_source.stop()
        if self.pipeline is not None:
            self.pipeline.close(video_path=None)
            self.pipeline = None
        self._update(running=False, source_opened=False)
        LOGGER.info("Streamlit realtime session stopped source=%s camera=%s", self.source, self.camera_id)

    def read_snapshot(self) -> RealtimeSnapshot:
        with self.lock:
            frame = self.snapshot.frame.copy() if self.snapshot.frame is not None else None
            return RealtimeSnapshot(
                frame=frame,
                metrics=dict(self.snapshot.metrics),
                detail=self.snapshot.detail,
                frame_index=self.snapshot.frame_index,
                processed_frames=self.snapshot.processed_frames,
                displayed_frames=self.snapshot.displayed_frames,
                dropped_frames=self.snapshot.dropped_frames,
                last_error=self.snapshot.last_error,
                source_opened=self.snapshot.source_opened,
                running=self.snapshot.running,
            )

    def is_running(self) -> bool:
        return self.worker is not None and self.worker.is_alive() and not self.stop_event.is_set()

    def _loop(self) -> None:
        try:
            self.pipeline = FacePipeline(
                settings=self.settings,
                camera_id=self.camera_id,
                camera_name=self.camera_name,
                site_name=self.site_name,
                source_type="REALTIME",
                source_name=str(self.source),
            )
        except Exception as exc:
            LOGGER.exception("Realtime pipeline initialization failed")
            self._update(last_error=str(exc), running=False)
            return

        min_interval = 1.0 / max(float(self.settings.process_fps), 1.0)
        last_process_time = 0.0
        processed_frames = 0
        displayed_frames = 0
        dropped_frames = 0
        latest_metrics: dict[str, Any] = {}
        latest_detail = ""

        while not self.stop_event.is_set():
            packet = self.frame_source.read_latest()
            if packet is None:
                self._update(source_opened=self.frame_source.opened, last_error=None)
                time.sleep(0.02)
                continue

            if packet.frame_index == self.last_seen_frame:
                time.sleep(0.005)
                continue

            if self.last_seen_frame >= 0 and packet.frame_index > self.last_seen_frame + 1:
                dropped_frames += packet.frame_index - self.last_seen_frame - 1
            self.last_seen_frame = packet.frame_index
            displayed_frames += 1

            now = time.monotonic()
            should_process = (
                packet.frame_index % self.process_every == 0
                and packet.frame_index != self.last_processed_source_frame
                and now - last_process_time >= min_interval
            )
            try:
                if should_process:
                    result = self.pipeline.process_frame(packet.frame, packet.frame_index)
                    frame = result.annotated_frame
                    latest_metrics = dict(result.metrics)
                    latest_detail = self._format_rejects(latest_metrics)
                    processed_frames += 1
                    last_process_time = now
                    self.last_processed_source_frame = packet.frame_index
                else:
                    frame = self.pipeline.annotate_frame(packet.frame)
                self._update(
                    frame=frame,
                    metrics=latest_metrics,
                    detail=latest_detail,
                    frame_index=packet.frame_index,
                    processed_frames=processed_frames,
                    displayed_frames=displayed_frames,
                    dropped_frames=dropped_frames,
                    last_error=None,
                    source_opened=self.frame_source.opened,
                    running=True,
                )
            except Exception as exc:
                LOGGER.exception("Realtime processing failed")
                self._update(last_error=str(exc), source_opened=self.frame_source.opened, running=True)
                time.sleep(0.1)

    def _update(self, **fields: Any) -> None:
        with self.lock:
            for key, value in fields.items():
                setattr(self.snapshot, key, value)

    @staticmethod
    def _format_rejects(metrics: dict[str, Any]) -> str:
        rejects = metrics.get("reject_reasons") or {}
        providers = metrics.get("providers") or {}
        reject_text = ", ".join(f"{key}: {value}" for key, value in rejects.items()) or "none"
        recognizer = ", ".join(providers.get("recognizer") or []) or "unknown"
        return f"reject reasons: {reject_text} | recognizer provider: {recognizer}"
