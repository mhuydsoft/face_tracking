from __future__ import annotations

import json
import logging
from pathlib import Path
from threading import Lock
from typing import Any

from app.config import Settings
from app.utils.time_utils import utc_now

LOGGER = logging.getLogger(__name__)


class PerfLogger:
    def __init__(self, settings: Settings, camera_id: str, source_type: str) -> None:
        self.enabled = settings.perf_log_enabled
        self.path = Path(settings.perf_log_dir) / f"{camera_id}_{source_type.lower()}.jsonl"
        self.lock = Lock()
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, row: dict[str, Any]) -> None:
        if not self.enabled:
            return
        payload = dict(row)
        payload.setdefault("timestamp", utc_now().isoformat())
        try:
            with self.lock:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(payload, ensure_ascii=True, default=str) + "\n")
        except Exception:
            LOGGER.exception("Failed to write performance log: %s", self.path)
