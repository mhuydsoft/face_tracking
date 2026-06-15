from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency
    load_dotenv = None


PRESETS: Dict[str, Dict[str, Any]] = {
    "fast": {
        "process_fps": 4,
        "det_size": 480,
        "recognition_interval_frames": 8,
        "min_good_crops_to_recognize": 2,
        "max_faces_per_frame": 3,
    },
    "balanced": {
        "process_fps": 8,
        "det_size": 640,
        "recognition_interval_frames": 5,
        "min_good_crops_to_recognize": 3,
        "max_faces_per_frame": 5,
    },
    "accurate": {
        "process_fps": 12,
        "det_size": 800,
        "recognition_interval_frames": 3,
        "min_good_crops_to_recognize": 5,
        "max_faces_per_frame": 10,
    },
}


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return int(value)


def _float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return float(value)


def _str(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    app_env: str = "dev"

    insightface_root: str = "./insightface"
    insightface_model_name: str = "antelopev2"
    use_gpu: bool = False
    gpu_ctx_id: int = 0

    database_url: str = "postgresql+psycopg2://face_user:face_password@localhost:5432/face_cctv"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "face_embeddings"

    output_dir: str = "./outputs"
    crops_dir: str = "./outputs/crops"
    aligned_dir: str = "./outputs/aligned"
    annotated_video_dir: str = "./outputs/annotated_videos"
    snapshots_dir: str = "./outputs/snapshots"
    logs_dir: str = "./outputs/logs"

    det_size: int = 640
    detection_threshold: float = 0.5

    process_fps: int = 8
    frame_skip: int = 1
    recognition_interval_frames: int = 5

    min_face_size: int = 50
    min_quality_score: float = 0.55
    min_pose_score: float = 0.55
    min_landmark_score: float = 0.60
    min_sharpness_score: float = 0.20
    min_brightness_score: float = 0.30
    max_faces_per_frame: int = 5
    save_low_quality_crops: bool = False
    top_k_crops_per_track: int = 5
    min_good_crops_to_recognize: int = 3

    known_match_threshold: float = 0.55
    unknown_match_threshold: float = 0.55
    top1_top2_margin: float = 0.08
    stable_match_count: int = 3
    unknown_stable_match_count: int = 2

    auto_enroll_unknown: bool = True
    auto_enroll_min_quality: float = 0.65
    auto_enroll_min_detection_score: float = 0.60
    auto_enroll_min_size_score: float = 0.0
    unknown_extra_capture_vectors: int = 2
    unknown_vector_max_count: int = 12

    track_iou_threshold: float = 0.3
    track_max_missed_frames: int = 20
    track_min_hits: int = 2

    draw_show_fps: bool = True
    perf_log_enabled: bool = True
    perf_log_dir: str = "./outputs/logs/perf"

    @property
    def model_pack_dir(self) -> Path:
        return Path(self.insightface_root) / "models" / self.insightface_model_name

    def with_preset(self, preset: str | None) -> "Settings":
        if not preset:
            return self
        key = preset.lower()
        if key not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Valid presets: {', '.join(PRESETS)}")
        return replace(self, **PRESETS[key])

    def ensure_directories(self) -> None:
        for path in [
            self.output_dir,
            self.crops_dir,
            self.aligned_dir,
            self.annotated_video_dir,
            self.snapshots_dir,
            self.logs_dir,
            self.perf_log_dir,
            "./data/videos",
            "./data/gallery",
        ]:
            Path(path).mkdir(parents=True, exist_ok=True)


def _settings_from_env(defaults: Settings) -> Settings:
    return Settings(
        app_env=_str("APP_ENV", defaults.app_env),
        insightface_root=_str("INSIGHTFACE_ROOT", defaults.insightface_root),
        insightface_model_name=_str("INSIGHTFACE_MODEL_NAME", defaults.insightface_model_name),
        use_gpu=_bool("USE_GPU", defaults.use_gpu),
        gpu_ctx_id=_int("GPU_CTX_ID", defaults.gpu_ctx_id),
        database_url=_str("DATABASE_URL", defaults.database_url),
        qdrant_url=_str("QDRANT_URL", defaults.qdrant_url),
        qdrant_collection=_str("QDRANT_COLLECTION", defaults.qdrant_collection),
        output_dir=_str("OUTPUT_DIR", defaults.output_dir),
        crops_dir=_str("CROPS_DIR", defaults.crops_dir),
        aligned_dir=_str("ALIGNED_DIR", defaults.aligned_dir),
        annotated_video_dir=_str("ANNOTATED_VIDEO_DIR", defaults.annotated_video_dir),
        snapshots_dir=_str("SNAPSHOTS_DIR", defaults.snapshots_dir),
        logs_dir=_str("LOGS_DIR", defaults.logs_dir),
        det_size=_int("DET_SIZE", defaults.det_size),
        detection_threshold=_float("DETECTION_THRESHOLD", defaults.detection_threshold),
        process_fps=_int("PROCESS_FPS", defaults.process_fps),
        frame_skip=_int("FRAME_SKIP", defaults.frame_skip),
        recognition_interval_frames=_int("RECOGNITION_INTERVAL_FRAMES", defaults.recognition_interval_frames),
        min_face_size=_int("MIN_FACE_SIZE", defaults.min_face_size),
        min_quality_score=_float("MIN_QUALITY_SCORE", defaults.min_quality_score),
        min_pose_score=_float("MIN_POSE_SCORE", defaults.min_pose_score),
        min_landmark_score=_float("MIN_LANDMARK_SCORE", defaults.min_landmark_score),
        min_sharpness_score=_float("MIN_SHARPNESS_SCORE", defaults.min_sharpness_score),
        min_brightness_score=_float("MIN_BRIGHTNESS_SCORE", defaults.min_brightness_score),
        max_faces_per_frame=_int("MAX_FACES_PER_FRAME", defaults.max_faces_per_frame),
        save_low_quality_crops=_bool("SAVE_LOW_QUALITY_CROPS", defaults.save_low_quality_crops),
        top_k_crops_per_track=_int("TOP_K_CROPS_PER_TRACK", defaults.top_k_crops_per_track),
        min_good_crops_to_recognize=_int("MIN_GOOD_CROPS_TO_RECOGNIZE", defaults.min_good_crops_to_recognize),
        known_match_threshold=_float("KNOWN_MATCH_THRESHOLD", defaults.known_match_threshold),
        unknown_match_threshold=_float("UNKNOWN_MATCH_THRESHOLD", defaults.unknown_match_threshold),
        top1_top2_margin=_float("TOP1_TOP2_MARGIN", defaults.top1_top2_margin),
        stable_match_count=_int("STABLE_MATCH_COUNT", defaults.stable_match_count),
        unknown_stable_match_count=_int("UNKNOWN_STABLE_MATCH_COUNT", defaults.unknown_stable_match_count),
        auto_enroll_unknown=_bool("AUTO_ENROLL_UNKNOWN", defaults.auto_enroll_unknown),
        auto_enroll_min_quality=_float("AUTO_ENROLL_MIN_QUALITY", defaults.auto_enroll_min_quality),
        auto_enroll_min_detection_score=_float("AUTO_ENROLL_MIN_DETECTION_SCORE", defaults.auto_enroll_min_detection_score),
        auto_enroll_min_size_score=_float("AUTO_ENROLL_MIN_SIZE_SCORE", defaults.auto_enroll_min_size_score),
        unknown_extra_capture_vectors=_int("UNKNOWN_EXTRA_CAPTURE_VECTORS", defaults.unknown_extra_capture_vectors),
        unknown_vector_max_count=_int("UNKNOWN_VECTOR_MAX_COUNT", defaults.unknown_vector_max_count),
        track_iou_threshold=_float("TRACK_IOU_THRESHOLD", defaults.track_iou_threshold),
        track_max_missed_frames=_int("TRACK_MAX_MISSED_FRAMES", defaults.track_max_missed_frames),
        track_min_hits=_int("TRACK_MIN_HITS", defaults.track_min_hits),
        draw_show_fps=_bool("DRAW_SHOW_FPS", defaults.draw_show_fps),
        perf_log_enabled=_bool("PERF_LOG_ENABLED", defaults.perf_log_enabled),
        perf_log_dir=_str("PERF_LOG_DIR", defaults.perf_log_dir),
    )


def load_settings(env_file: str | None = ".env", preset: str | None = None) -> Settings:
    if load_dotenv is not None and env_file:
        load_dotenv(env_file, override=False)

    selected_preset = preset or _str("PRESET", "balanced")
    settings = _settings_from_env(Settings().with_preset(selected_preset))
    if preset is not None:
        settings = settings.with_preset(preset)
    settings.ensure_directories()
    return settings
