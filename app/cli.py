from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from app.config import PRESETS, load_settings
from app.models.insightface_backend import inspect_model_pack
from app.utils.logging_utils import setup_logging

LOGGER = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(prog="face-cctv-poc")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_parser = sub.add_parser("inspect-models", help="Print ONNX model input/output metadata")
    inspect_parser.add_argument("--preset", default=None, choices=sorted(PRESETS))

    video_parser = sub.add_parser("video", help="Process a local video file")
    video_parser.add_argument("--input", required=True)
    video_parser.add_argument("--camera-id", required=True)
    video_parser.add_argument("--camera-name")
    video_parser.add_argument("--site-name")
    video_parser.add_argument("--output")
    video_parser.add_argument("--display", action="store_true")
    video_parser.add_argument("--preset", default=None, choices=sorted(PRESETS))

    realtime_parser = sub.add_parser("realtime", help="Process webcam index or RTSP URL")
    realtime_parser.add_argument("--source", required=True)
    realtime_parser.add_argument("--camera-id", required=True)
    realtime_parser.add_argument("--camera-name")
    realtime_parser.add_argument("--site-name")
    realtime_parser.add_argument("--display", action="store_true")
    realtime_parser.add_argument("--preset", default=None, choices=sorted(PRESETS))

    enroll_parser = sub.add_parser("enroll", help="Enroll known people from data/gallery")
    enroll_parser.add_argument("--gallery", default="data/gallery")
    enroll_parser.add_argument("--preset", default=None, choices=sorted(PRESETS))

    args = parser.parse_args()
    settings = load_settings(env_file=args.env_file, preset=getattr(args, "preset", None))
    setup_logging(settings.logs_dir, getattr(logging, args.log_level))

    if args.command == "inspect-models":
        rows = inspect_model_pack(settings.model_pack_dir, use_gpu=settings.use_gpu)
        print(json.dumps(rows, indent=2, default=str))
        return

    if args.command == "video":
        from app.pipeline.video_runner import VideoRunner

        result = VideoRunner(settings).run(
            input_path=args.input,
            camera_id=args.camera_id,
            camera_name=args.camera_name,
            site_name=args.site_name,
            output_path=args.output,
            display=args.display,
        )
        print(json.dumps(result.__dict__, indent=2))
        return

    if args.command == "realtime":
        from app.pipeline.realtime_runner import RealtimeRunner

        RealtimeRunner(settings).run(
            source=_parse_source(args.source),
            camera_id=args.camera_id,
            camera_name=args.camera_name,
            site_name=args.site_name,
            display=args.display,
        )
        return

    if args.command == "enroll":
        count = enroll_gallery(settings, args.gallery)
        print(json.dumps({"enrolled_embeddings": count}, indent=2))
        return


def _parse_source(value: str) -> int | str:
    return int(value) if value.isdigit() else value


def enroll_gallery(settings, gallery_path: str) -> int:
    import cv2

    from app.models.face_quality import FaceQualityScorer
    from app.models.face_recognizer import FaceRecognizer, OnnxFaceRecognizer
    from app.models.insightface_backend import InsightFaceBackend
    from app.storage.qdrant_store import QdrantStore
    from app.storage.repository import Repository
    from app.utils.alignment import norm_crop
    from app.utils.time_utils import utc_iso

    gallery = Path(gallery_path)
    if not gallery.exists():
        raise FileNotFoundError(f"Gallery directory does not exist: {gallery}")
    repository = Repository(settings)
    qdrant = QdrantStore(settings)
    backend = InsightFaceBackend(settings)
    direct = OnnxFaceRecognizer(Path(settings.model_pack_dir) / "glintr100.onnx", use_gpu=settings.use_gpu)
    recognizer = FaceRecognizer(backend, direct)
    quality = FaceQualityScorer(settings.min_face_size)

    enrolled = 0
    for person_dir in sorted(path for path in gallery.iterdir() if path.is_dir()):
        display_code = repository.next_person_code("PERSON")
        name = person_dir.name.replace("_", " ")
        person = repository.create_person(display_code=display_code, name=name, person_type="KNOWN", group_type="STAFF")
        for image_path in sorted(_iter_images(person_dir)):
            image = cv2.imread(str(image_path))
            if image is None:
                LOGGER.warning("Skipping unreadable image: %s", image_path)
                continue
            detections = backend.detect(image)
            if not detections:
                LOGGER.warning("No face found in gallery image: %s", image_path)
                continue
            detection = max(detections, key=lambda det: det.det_score * max(det.width, 1.0) * max(det.height, 1.0))
            q = quality.score(image, detection.bbox, detection.landmarks_5, detection.det_score)
            if q.quality_score < settings.min_quality_score:
                LOGGER.warning("Low quality gallery image skipped: %s q=%.2f", image_path, q.quality_score)
                continue
            aligned = norm_crop(image, detection.landmarks_5, detection.bbox, image_size=112)
            embedding = recognizer.embed_aligned(aligned)
            if embedding is None:
                embedding = detection.embedding
            if embedding is None:
                LOGGER.warning("No embedding produced for gallery image: %s", image_path)
                continue
            payload = {
                "person_id": person["id"],
                "person_code": person["display_code"],
                "person_name": person["name"],
                "person_type": person["person_type"],
                "capture_id": None,
                "track_id": None,
                "camera_id": "GALLERY",
                "quality_score": q.quality_score,
                "source": "GALLERY",
                "image_path": str(image_path),
                "created_at": utc_iso(),
            }
            qdrant.upsert_embedding(embedding, payload=payload)
            enrolled += 1
            LOGGER.info("Enrolled %s from %s q=%.2f", person["name"], image_path, q.quality_score)
    return enrolled


def _iter_images(folder: Path):
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for path in folder.rglob("*"):
        if path.suffix.lower() in extensions:
            yield path


if __name__ == "__main__":
    main()
