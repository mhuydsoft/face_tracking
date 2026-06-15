from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass
class FramePacket:
    frame_index: int
    frame: np.ndarray
    timestamp_monotonic: float


class VideoFileSource:
    def __init__(self, path: str) -> None:
        self.path = path
        self.cap: cv2.VideoCapture | None = None
        self.fps = 0.0
        self.frame_count = 0
        self.width = 0
        self.height = 0

    def open(self) -> None:
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Could not open video file: {self.path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        LOGGER.info("Opened video %s fps=%.2f frames=%d size=%dx%d", self.path, self.fps, self.frame_count, self.width, self.height)

    def __iter__(self) -> Iterator[FramePacket]:
        if self.cap is None:
            self.open()
        assert self.cap is not None
        index = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            yield FramePacket(frame_index=index, frame=frame, timestamp_monotonic=time.monotonic())
            index += 1

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            LOGGER.info("Closed video %s", self.path)


class RealtimeCameraSource:
    def __init__(self, source: int | str, retry_delay: float = 2.0) -> None:
        self.source = source
        self.retry_delay = retry_delay
        self.cap: cv2.VideoCapture | None = None
        self.latest: FramePacket | None = None
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.frame_index = 0
        self.opened = False

    def start(self) -> None:
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._loop, name="RealtimeCameraSource", daemon=True)
        self.thread.start()

    def read_latest(self) -> FramePacket | None:
        with self.lock:
            if self.latest is None:
                return None
            return FramePacket(
                frame_index=self.latest.frame_index,
                frame=self.latest.frame.copy(),
                timestamp_monotonic=self.latest.timestamp_monotonic,
            )

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3.0)
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.opened = False
        LOGGER.info("Realtime source closed: %s", self.source)

    def _open_capture(self) -> bool:
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(self.source)
        self.opened = bool(self.cap.isOpened())
        if self.opened:
            try:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            LOGGER.info("Realtime source opened: %s", self.source)
        else:
            LOGGER.warning("Could not open realtime source: %s", self.source)
        return self.opened

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            if self.cap is None or not self.opened:
                if not self._open_capture():
                    time.sleep(self.retry_delay)
                    continue
            assert self.cap is not None
            ok, frame = self.cap.read()
            if not ok:
                LOGGER.warning("Realtime source read failed: %s", self.source)
                self.opened = False
                time.sleep(self.retry_delay)
                continue
            packet = FramePacket(self.frame_index, frame, time.monotonic())
            self.frame_index += 1
            with self.lock:
                self.latest = packet
