from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROI_CONFIG_PATH = Path("data/camera_rois.json")


def load_roi_config(path: str | Path = ROI_CONFIG_PATH) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def save_roi_config(config: dict[str, Any], path: str | Path = ROI_CONFIG_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def get_camera_roi(camera_id: str, path: str | Path = ROI_CONFIG_PATH) -> list[list[int]]:
    item = load_roi_config(path).get(camera_id) or {}
    if not item.get("enabled", True):
        return []
    polygon = item.get("polygon") or []
    points: list[list[int]] = []
    for point in polygon:
        if isinstance(point, (list, tuple)) and len(point) == 2:
            points.append([int(point[0]), int(point[1])])
    return points if len(points) >= 3 else []


def set_camera_roi(camera_id: str, polygon: list[list[int]], enabled: bool = True, path: str | Path = ROI_CONFIG_PATH) -> None:
    config = load_roi_config(path)
    config[camera_id] = {"enabled": enabled, "polygon": polygon}
    save_roi_config(config, path)


def bbox_center_inside_roi(bbox: np.ndarray, polygon: list[list[int]]) -> bool:
    if not polygon:
        return True
    x1, y1, x2, y2 = [float(v) for v in bbox]
    center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    contour = np.asarray(polygon, dtype=np.int32)
    return cv2.pointPolygonTest(contour, center, False) >= 0
