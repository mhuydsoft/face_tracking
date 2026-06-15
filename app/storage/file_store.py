from __future__ import annotations

from pathlib import Path

import numpy as np

from app.config import Settings
from app.utils.image_utils import safe_imwrite


class FileStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        Path(settings.crops_dir).mkdir(parents=True, exist_ok=True)
        Path(settings.aligned_dir).mkdir(parents=True, exist_ok=True)
        Path(settings.annotated_video_dir).mkdir(parents=True, exist_ok=True)

    def save_capture_images(
        self,
        track_code: str,
        frame_index: int,
        quality_score: float,
        crop: np.ndarray,
        aligned: np.ndarray,
    ) -> tuple[str, str]:
        filename = f"{track_code}_frame_{frame_index:08d}_q_{quality_score:.2f}.jpg"
        crop_path = Path(self.settings.crops_dir) / track_code / filename
        aligned_path = Path(self.settings.aligned_dir) / track_code / filename
        safe_imwrite(crop_path, crop)
        safe_imwrite(aligned_path, aligned)
        return str(crop_path), str(aligned_path)
