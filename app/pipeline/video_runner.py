from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2

from app.config import Settings
from app.pipeline.face_pipeline import FacePipeline
from app.pipeline.frame_source import VideoFileSource

LOGGER = logging.getLogger(__name__)


@dataclass
class VideoRunResult:
    frames_read: int
    frames_processed: int
    output_path: str | None


class VideoRunner:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def run(
        self,
        input_path: str,
        camera_id: str,
        camera_name: str | None = None,
        site_name: str | None = None,
        output_path: str | None = None,
        display: bool = False,
    ) -> VideoRunResult:
        source = VideoFileSource(input_path)
        source.open()
        output_path = output_path or self._default_output_path(input_path)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        writer = self._writer(output_path, source.fps or self.settings.process_fps, source.width, source.height)
        pipeline = FacePipeline(
            settings=self.settings,
            camera_id=camera_id,
            camera_name=camera_name,
            site_name=site_name,
            source_type="VIDEO",
            source_name=input_path,
        )
        stride = self._process_stride(source.fps)
        LOGGER.info("Video processing stride=%d target_process_fps=%d", stride, self.settings.process_fps)
        frames_read = 0
        frames_processed = 0
        try:
            iterator = iter(source)
            try:
                from tqdm import tqdm

                iterator = tqdm(iterator, total=source.frame_count or None, desc="video")
            except Exception:
                pass
            for packet in iterator:
                frames_read += 1
                if packet.frame_index % stride == 0:
                    result = pipeline.process_frame(packet.frame, packet.frame_index)
                    annotated = result.annotated_frame
                    frames_processed += 1
                else:
                    annotated = pipeline.annotate_frame(packet.frame)
                writer.write(annotated)
                if display:
                    cv2.imshow("face-cctv-poc", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            pipeline.close(video_path=output_path)
            writer.release()
            source.release()
            if display:
                cv2.destroyAllWindows()
        LOGGER.info("Video complete frames_read=%d processed=%d output=%s", frames_read, frames_processed, output_path)
        return VideoRunResult(frames_read=frames_read, frames_processed=frames_processed, output_path=output_path)

    def _process_stride(self, source_fps: float) -> int:
        fps_stride = 1
        if source_fps > 0 and self.settings.process_fps > 0:
            fps_stride = max(1, round(source_fps / self.settings.process_fps))
        return max(1, self.settings.frame_skip, fps_stride)

    def _writer(self, output_path: str, fps: float, width: int, height: int) -> cv2.VideoWriter:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, max(float(fps), 1.0), (width, height))
        if not writer.isOpened():
            raise IOError(f"Could not create annotated video: {output_path}")
        return writer

    def _default_output_path(self, input_path: str) -> str:
        stem = Path(input_path).stem
        return str(Path(self.settings.annotated_video_dir) / f"{stem}_annotated.mp4")
