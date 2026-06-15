from __future__ import annotations

import logging
import time

import cv2

from app.config import Settings
from app.pipeline.face_pipeline import FacePipeline
from app.pipeline.frame_source import RealtimeCameraSource

LOGGER = logging.getLogger(__name__)


class RealtimeRunner:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def run(
        self,
        source: int | str,
        camera_id: str,
        camera_name: str | None = None,
        site_name: str | None = None,
        display: bool = True,
    ) -> None:
        frame_source = RealtimeCameraSource(source)
        pipeline = FacePipeline(
            settings=self.settings,
            camera_id=camera_id,
            camera_name=camera_name,
            site_name=site_name,
            source_type="REALTIME",
            source_name=str(source),
        )
        frame_source.start()
        last_processed = -1
        min_interval = 1.0 / max(float(self.settings.process_fps), 1.0)
        last_time = 0.0
        LOGGER.info("Realtime processing started source=%s", source)
        try:
            while True:
                packet = frame_source.read_latest()
                if packet is None:
                    time.sleep(0.05)
                    continue
                if packet.frame_index == last_processed:
                    time.sleep(0.005)
                    continue
                now = time.monotonic()
                if now - last_time < min_interval:
                    if display:
                        annotated = pipeline.annotate_frame(packet.frame)
                        cv2.imshow("face-cctv-poc", annotated)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    continue
                last_time = now
                last_processed = packet.frame_index
                result = pipeline.process_frame(packet.frame, packet.frame_index)
                LOGGER.debug(
                    "realtime frame=%d faces=%d tracks=%d latency=%.1fms fps=%.1f",
                    packet.frame_index,
                    result.detections_count,
                    result.active_tracks_count,
                    result.latency_ms,
                    result.fps,
                )
                if display:
                    cv2.imshow("face-cctv-poc", result.annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            pipeline.close(video_path=None)
            frame_source.stop()
            if display:
                cv2.destroyAllWindows()
            LOGGER.info("Realtime processing stopped source=%s", source)
