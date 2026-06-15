from __future__ import annotations

import logging
import time
from dataclasses import replace
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Any

import numpy as np

from app.config import Settings
from app.models.face_detector import FaceDetection
from app.models.face_quality import FaceQualityScorer
from app.models.face_recognizer import FaceRecognizer, OnnxFaceRecognizer
from app.models.insightface_backend import InsightFaceBackend
from app.storage.file_store import FileStore
from app.storage.qdrant_store import QdrantStore, VectorSearchResult
from app.storage.repository import Repository
from app.tracking.iou_tracker import IouTracker
from app.tracking.track import BestCapture, Track
from app.utils.alignment import mean_embedding, norm_crop
from app.utils.drawing import DrawTrack, FpsMeter, draw_tracks
from app.utils.image_utils import crop_bbox
from app.utils.perf_logger import PerfLogger
from app.utils.roi import bbox_center_inside_roi, get_camera_roi
from app.utils.time_utils import utc_iso, utc_now

LOGGER = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    annotated_frame: np.ndarray
    detections_count: int
    accepted_faces: int
    rejected_faces: int
    active_tracks_count: int
    latency_ms: float
    fps: float
    metrics: dict[str, Any]


class FacePipeline:
    def __init__(
        self,
        settings: Settings,
        camera_id: str,
        camera_name: str | None = None,
        site_name: str | None = None,
        source_type: str = "VIDEO",
        source_name: str | None = None,
        repository: Repository | None = None,
        qdrant: QdrantStore | None = None,
        backend: InsightFaceBackend | None = None,
    ) -> None:
        self.settings = settings
        self.camera_code = camera_id
        self.camera_name = camera_name
        self.site_name = site_name
        self.source_type = source_type
        self.source_name = source_name
        self.repository = repository or Repository(settings)
        self.qdrant = qdrant or QdrantStore(settings)
        self.camera_db_id = self.repository.get_or_create_camera(
            camera_code=camera_id,
            name=camera_name,
            site_name=site_name,
            source_url=source_name,
        )
        self.backend = backend or InsightFaceBackend(settings)
        direct_path = Path(settings.model_pack_dir) / "glintr100.onnx"
        self.direct_recognizer = OnnxFaceRecognizer(direct_path, use_gpu=settings.use_gpu)
        self.recognizer = FaceRecognizer(self.backend, self.direct_recognizer)
        self.quality = FaceQualityScorer(min_face_size=settings.min_face_size)
        self.tracker = IouTracker(settings.track_iou_threshold, settings.track_max_missed_frames)
        self.file_store = FileStore(settings)
        self.fps_meter = FpsMeter()
        self.perf_logger = PerfLogger(settings, camera_id=camera_id, source_type=source_type)
        self.roi_polygon = get_camera_roi(camera_id)
        self._frame_metrics: dict[str, Any] = {}

    def process_frame(self, frame: np.ndarray, frame_index: int, timestamp: datetime | None = None) -> PipelineResult:
        timestamp = timestamp or utc_now()
        start = time.perf_counter()
        self._frame_metrics = {
            "camera_id": self.camera_code,
            "source_type": self.source_type,
            "frame_index": frame_index,
            "det_ms": 0.0,
            "quality_ms": 0.0,
            "embedding_ms": 0.0,
            "qdrant_ms": 0.0,
            "db_ms": 0.0,
            "draw_ms": 0.0,
        }
        detections = self._time_block("det_ms", lambda: self.backend.detect(frame))
        accepted, rejected = self._filter_detections(frame, detections)
        LOGGER.debug("frame=%d faces=%d accepted=%d rejected=%d", frame_index, len(detections), len(accepted), len(rejected))
        update = self.tracker.update(accepted, frame_index, timestamp)

        for track in update.created:
            self._register_track(track)

        for track, detection in update.matched:
            self._handle_visible_track(frame, frame_index, timestamp, track, detection)

        for track in update.finalized:
            self.finalize_track(track, video_path=None)

        latency_ms = (time.perf_counter() - start) * 1000.0
        fps = self.fps_meter.tick()
        draw_start = time.perf_counter()
        annotated = self.annotate_frame(frame, fps=fps, latency_ms=latency_ms)
        self._frame_metrics["draw_ms"] += (time.perf_counter() - draw_start) * 1000.0
        self._frame_metrics.update(
            {
                "total_frame_ms": latency_ms,
                "faces_per_frame": len(detections),
                "accepted_faces": len(accepted),
                "rejected_faces": len(rejected),
                "active_tracks": len(update.active),
                "processed_fps": fps,
                "providers": self._providers(),
                "reject_reasons": self._reject_counts(rejected),
            }
        )
        self.perf_logger.write(self._frame_metrics)
        return PipelineResult(
            annotated_frame=annotated,
            detections_count=len(detections),
            accepted_faces=len(accepted),
            rejected_faces=len(rejected),
            active_tracks_count=len(update.active),
            latency_ms=latency_ms,
            fps=fps,
            metrics=dict(self._frame_metrics),
        )

    def annotate_frame(self, frame: np.ndarray, fps: float | None = None, latency_ms: float | None = None) -> np.ndarray:
        return draw_tracks(
            frame,
            self._draw_tracks(),
            camera_id=self.camera_code,
            fps=fps,
            latency_ms=latency_ms,
            roi_polygon=self.roi_polygon,
        )

    def close(self, video_path: str | None = None) -> None:
        for track in self.tracker.finalize_all():
            self.finalize_track(track, video_path=video_path)

    def finalize_track(self, track: Track, video_path: str | None = None) -> None:
        if track.identity_state == "CHECKING":
            if len(track.good_embeddings(self.settings.min_quality_score)) >= self.settings.min_good_crops_to_recognize:
                self._recognize_track(track, final=True)
            else:
                track.set_identity(None, "LOW_QUALITY", None, "LOW_QUALITY")
                self.repository.create_event(
                    event_type="LOW_QUALITY",
                    camera_id=self.camera_db_id,
                    track_id=track.db_id,
                    person_id=None,
                    timestamp=track.end_time,
                    frame_index=track.end_frame,
                    label="LOW_QUALITY",
                    video_path=video_path,
                    message="Track finalized without enough quality crops",
                )
        best_capture_id = track.best_captures[0].capture_id if track.best_captures else None
        self.repository.update_track_final(
            track_id=track.db_id,
            end_time=track.end_time,
            frame_end=track.end_frame,
            final_person_id=track.confirmed_person_id,
            final_label=track.label,
            final_similarity=track.confirmed_similarity,
            status=track.identity_state,
            best_capture_id=best_capture_id,
        )
        LOGGER.info("Finalized %s label=%s similarity=%s", track.code, track.label, track.confirmed_similarity)

    def _register_track(self, track: Track) -> None:
        if track.db_id is None:
            db_start = time.perf_counter()
            try:
                track.db_id = self.repository.create_track(
                    track_code=track.code,
                    camera_db_id=self.camera_db_id,
                    source_type=self.source_type,
                    source_name=self.source_name,
                    start_time=track.start_time,
                    frame_start=track.start_frame,
                )
                self.repository.create_event(
                    event_type="APPEAR",
                    camera_id=self.camera_db_id,
                    track_id=track.db_id,
                    person_id=None,
                    timestamp=track.start_time,
                    frame_index=track.start_frame,
                    label="checking...",
                    message=f"{track.code} appeared",
                )
            finally:
                self._add_ms("db_ms", db_start)
            LOGGER.info("Created track %s", track.code)

    def _handle_visible_track(self, frame: np.ndarray, frame_index: int, timestamp: datetime, track: Track, detection: object) -> None:
        self._register_track(track)
        quality = detection.quality_result or self.quality.score(frame, detection.bbox, detection.landmarks_5, detection.det_score)
        if detection.quality_result is None:
            self._frame_metrics["quality_ms"] += 0.0
        crop = crop_bbox(frame, detection.bbox)
        aligned = norm_crop(frame, detection.landmarks_5, detection.bbox, image_size=112)
        embedding = None
        if self._passes_quality_gate(detection, quality) is None:
            emb_start = time.perf_counter()
            embedding = self.recognizer.embed_aligned(aligned)
            self._add_ms("embedding_ms", emb_start)
            if embedding is None:
                embedding = detection.embedding
        crop_path = None
        aligned_path = None
        if self.settings.save_low_quality_crops or self._passes_quality_gate(detection, quality) is None:
            try:
                crop_path, aligned_path = self.file_store.save_capture_images(
                    track_code=track.code,
                    frame_index=frame_index,
                    quality_score=quality.quality_score,
                    crop=crop,
                    aligned=aligned,
                )
            except Exception:
                LOGGER.exception("Failed to save capture images for %s frame=%d", track.code, frame_index)

        db_start = time.perf_counter()
        try:
            capture_id = self.repository.create_capture(
                track_id=track.db_id,
                camera_id=self.camera_db_id,
                person_id=track.confirmed_person_id,
                timestamp=timestamp,
                frame_index=frame_index,
                bbox=detection.bbox.tolist(),
                det_score=detection.det_score,
                quality=quality.as_dict(),
                crop_path=crop_path,
                aligned_path=aligned_path,
                embedding_id=None,
            )
        finally:
            self._add_ms("db_ms", db_start)
        track.add_capture(
            BestCapture(
                frame_index=frame_index,
                timestamp=timestamp,
                bbox=detection.bbox,
                det_score=detection.det_score,
                quality=quality.as_dict(),
                crop_path=crop_path,
                aligned_path=aligned_path,
                embedding=embedding,
                capture_id=capture_id,
            ),
            top_k=self.settings.top_k_crops_per_track,
        )

        due = frame_index - track.last_recognition_frame >= self.settings.recognition_interval_frames
        if due and track.identity_state == "CHECKING":
            track.last_recognition_frame = frame_index
            self._recognize_track(track, final=False)

    def _recognize_track(self, track: Track, final: bool) -> None:
        embeddings = track.good_embeddings(self.settings.min_quality_score)
        if len(embeddings) < self.settings.min_good_crops_to_recognize:
            return
        track_embedding = mean_embedding(embeddings)
        if track_embedding is None:
            return
        qdrant_start = time.perf_counter()
        results = self.qdrant.search(track_embedding, top_k=5)
        self._add_ms("qdrant_ms", qdrant_start)
        accepted = self._accepted_match(track, results, final=final)
        if accepted is not None:
            self._auto_merge_related_unknowns(accepted, results)
            self._assign_match(track, accepted, track_embedding)
            return
        if self._can_auto_enroll_unknown(track):
            fallback = self._auto_merge_candidate(results)
            if fallback is not None:
                self._assign_match(track, fallback, track_embedding)
                return
            self._auto_enroll_unknown(track, track_embedding)

    def _accepted_match(
        self,
        track: Track,
        results: list[VectorSearchResult],
        final: bool,
    ) -> VectorSearchResult | None:
        if not results:
            return None
        top1 = results[0]
        top_known = next((item for item in results if item.person_type not in {None, "UNKNOWN"}), None)
        top_unknown, unknown_support_count = self._best_unknown_candidate(results)
        unknown_support_bonus = min(0.03, 0.01 * max(0, unknown_support_count - 1))
        candidate = top1
        if top_known is not None and top_known.similarity >= self.settings.known_match_threshold:
            candidate = top_known
        elif top_unknown is not None:
            candidate = top_unknown
        is_known_identity = candidate.person_type not in {None, "UNKNOWN"}
        threshold = self.settings.known_match_threshold if is_known_identity else self.settings.unknown_match_threshold
        if not is_known_identity and unknown_support_count >= 2:
            threshold = max(0.0, threshold - 0.02)
        if candidate.similarity < threshold:
            return None
        top2 = next(
            (
                item
                for item in results
                if item.person_id != candidate.person_id
                and (not is_known_identity or item.person_type not in {None, "UNKNOWN"})
            ),
            None,
        )
        margin = self.settings.top1_top2_margin
        if not is_known_identity and unknown_support_count >= 2:
            margin = max(0.0, margin - 0.02)
        candidate_margin_score = candidate.similarity if is_known_identity else candidate.similarity + unknown_support_bonus
        if top2 is not None and (candidate_margin_score - top2.similarity) < margin:
            return None
        candidate_id = candidate.person_id or candidate.embedding_id
        if final or is_known_identity:
            return candidate
        stable_count = self.settings.unknown_stable_match_count
        count = track.update_candidate_history(candidate_id, stable_count)
        if count >= stable_count:
            return candidate
        return None

    def _best_unknown_candidate(self, results: list[VectorSearchResult]) -> tuple[VectorSearchResult | None, int]:
        grouped: dict[str, list[VectorSearchResult]] = {}
        for item in results:
            if item.person_type not in {None, "UNKNOWN"}:
                continue
            person_id = item.person_id
            if not person_id:
                continue
            grouped.setdefault(person_id, []).append(item)
        best_result: VectorSearchResult | None = None
        best_support_count = 0
        best_score = (-1.0, -1, -1.0)
        for items in grouped.values():
            items.sort(key=lambda entry: entry.similarity, reverse=True)
            best = items[0]
            support_count = len(items)
            avg_similarity = float(sum(entry.similarity for entry in items) / support_count)
            score = (best.similarity + min(0.03, 0.01 * max(0, support_count - 1)), support_count, avg_similarity)
            if score <= best_score:
                continue
            best_score = score
            best_support_count = support_count
            best_result = replace(best, payload={**best.payload, "support_count": support_count, "support_avg_similarity": avg_similarity})
        return best_result, best_support_count

    def _auto_merge_candidate(self, results: list[VectorSearchResult]) -> VectorSearchResult | None:
        candidate, support_count = self._best_unknown_candidate(results)
        if candidate is None:
            return None
        threshold = max(self.settings.unknown_match_threshold + 0.05, 0.50)
        if support_count >= 2:
            threshold = max(self.settings.unknown_match_threshold, threshold - 0.03)
        if candidate.similarity < threshold:
            return None
        return candidate

    def _auto_merge_related_unknowns(self, target: VectorSearchResult, results: list[VectorSearchResult]) -> None:
        if target.person_type != "UNKNOWN" or not target.person_id:
            return
        if not self.repository.available:
            return
        target_id = target.person_id
        threshold = max(self.settings.unknown_match_threshold + 0.08, 0.53)
        grouped: dict[str, list[VectorSearchResult]] = {}
        for item in results:
            if item.person_type != "UNKNOWN" or not item.person_id or item.person_id == target_id:
                continue
            if item.similarity < threshold:
                continue
            grouped.setdefault(item.person_id, []).append(item)

        for source_id, items in grouped.items():
            support_count = len(items)
            best_similarity = max(item.similarity for item in items)
            if support_count < 2 and best_similarity < threshold + 0.04:
                continue
            target_payload = {
                "person_id": target_id,
                "person_code": target.person_code,
                "person_name": target.person_name,
                "person_type": target.person_type,
                "source": "AUTO_MERGED_UNKNOWN",
            }
            self.qdrant.update_person_payload(source_id, target_payload)
            counts = self.repository.merge_person_into(
                source_id,
                target_id,
                merged_name=f"Auto-merged into {target.person_code or target_id}",
            )
            LOGGER.info(
                "Auto-merged unknown %s into %s support=%d best_similarity=%.3f counts=%s",
                source_id,
                target_id,
                support_count,
                best_similarity,
                counts,
            )

    def _assign_match(self, track: Track, result: VectorSearchResult, track_embedding: np.ndarray) -> None:
        result = self._resolve_match_person(result)
        label = result.person_name or result.person_code or result.person_id or "UNKNOWN_MATCH"
        state = "UNKNOWN" if result.person_type == "UNKNOWN" else "KNOWN"
        track.set_identity(result.person_id, label, result.similarity, state)
        if not track.metadata.get("match_event_sent"):
            db_start = time.perf_counter()
            try:
                self.repository.create_event(
                    event_type="MATCH",
                    camera_id=self.camera_db_id,
                    track_id=track.db_id,
                    person_id=result.person_id,
                    timestamp=track.end_time,
                    frame_index=track.end_frame,
                    label=label,
                    similarity=result.similarity,
                    image_path=track.best_captures[0].aligned_path if track.best_captures else None,
                    message=f"{track.code} matched {label}",
                )
            finally:
                self._add_ms("db_ms", db_start)
            track.metadata["match_event_sent"] = True
        self._upsert_track_embedding(track, track_embedding, source="CCTV_CROP", person_payload=result.payload)
        if result.person_type == "UNKNOWN":
            self._upsert_unknown_capture_embeddings(track, result.payload, source="UNKNOWN_MATCH_CAPTURE")
        LOGGER.info("Matched %s to %s similarity=%.3f", track.code, label, result.similarity)

    def _resolve_match_person(self, result: VectorSearchResult) -> VectorSearchResult:
        if not self.repository.available:
            return result

        person = self.repository.get_person(result.person_id)
        if person is None and result.person_code:
            person = self.repository.get_person_by_display_code(result.person_code)

        if person is None:
            if result.person_id:
                LOGGER.warning(
                    "Qdrant match %s points to missing person_id=%s; dropping FK for this match",
                    result.embedding_id,
                    result.person_id,
                )
            result.person_id = None
            result.payload = {**result.payload, "person_id": None}
            return result

        if person["id"] == result.person_id:
            return result

        fields = {
            "person_id": person["id"],
            "person_code": person["display_code"],
            "person_name": person.get("name"),
            "person_type": person["person_type"],
        }
        result.person_id = fields["person_id"]
        result.person_code = fields["person_code"]
        result.person_name = fields["person_name"]
        result.person_type = fields["person_type"]
        result.payload = {**result.payload, **fields}
        self.qdrant.update_embedding_payload(result.embedding_id, fields)
        LOGGER.info(
            "Repaired Qdrant match %s person_id using display_code=%s",
            result.embedding_id,
            result.person_code,
        )
        return result

    def _auto_enroll_unknown(self, track: Track, track_embedding: np.ndarray) -> None:
        if track.metadata.get("unknown_created"):
            return
        code = self.repository.next_person_code("UNKNOWN")
        person = self.repository.create_person(display_code=code, name=None, person_type="UNKNOWN", group_type="UNKNOWN")
        track.set_identity(person["id"], code, None, "UNKNOWN")
        payload = {
            "person_id": person["id"],
            "person_code": person["display_code"],
            "person_name": person.get("name"),
            "person_type": person["person_type"],
            "capture_id": track.best_captures[0].capture_id if track.best_captures else None,
            "track_id": track.db_id,
            "camera_id": self.camera_code,
            "quality_score": track.mean_quality,
            "source": "AUTO_ENROLL",
            "created_at": utc_iso(),
        }
        qdrant_start = time.perf_counter()
        self.qdrant.upsert_embedding(track_embedding, payload=payload)
        self._add_ms("qdrant_ms", qdrant_start)
        db_start = time.perf_counter()
        try:
            self.repository.create_event(
                event_type="UNKNOWN_CREATED",
                camera_id=self.camera_db_id,
                track_id=track.db_id,
                person_id=person["id"],
                timestamp=track.end_time,
                frame_index=track.end_frame,
                label=code,
                image_path=track.best_captures[0].aligned_path if track.best_captures else None,
                message=f"Auto-enrolled {code}",
            )
        finally:
            self._add_ms("db_ms", db_start)
        track.metadata["unknown_created"] = True
        self._upsert_unknown_capture_embeddings(track, payload, source="AUTO_ENROLL_CAPTURE")
        LOGGER.info("Auto-enrolled unknown %s from %s", code, track.code)

    def _can_auto_enroll_unknown(self, track: Track) -> bool:
        if not self.settings.auto_enroll_unknown:
            return False
        if track.mean_quality < self.settings.auto_enroll_min_quality:
            return False
        if not track.best_captures:
            return False
        best = track.best_captures[0]
        detection_score = float(best.quality.get("detection_score", best.det_score) or 0.0)
        size_score = float(best.quality.get("size_score", 0.0) or 0.0)
        if detection_score < self.settings.auto_enroll_min_detection_score:
            LOGGER.info(
                "Skip auto-enroll for %s: detection_score %.3f < %.3f",
                track.code,
                detection_score,
                self.settings.auto_enroll_min_detection_score,
            )
            return False
        if self.settings.auto_enroll_min_size_score > 0.0 and size_score < self.settings.auto_enroll_min_size_score:
            LOGGER.info(
                "Skip auto-enroll for %s: size_score %.3f < %.3f",
                track.code,
                size_score,
                self.settings.auto_enroll_min_size_score,
            )
            return False
        return True

    def _upsert_track_embedding(
        self,
        track: Track,
        track_embedding: np.ndarray,
        source: str,
        person_payload: dict[str, object],
    ) -> None:
        if track.metadata.get("mean_embedding_upserted"):
            return
        if track.mean_quality < self.settings.auto_enroll_min_quality:
            return
        payload = {
            "person_id": person_payload.get("person_id"),
            "person_code": person_payload.get("person_code"),
            "person_name": person_payload.get("person_name"),
            "person_type": person_payload.get("person_type"),
            "capture_id": track.best_captures[0].capture_id if track.best_captures else None,
            "track_id": track.db_id,
            "camera_id": self.camera_code,
            "quality_score": track.mean_quality,
            "source": source,
            "created_at": utc_iso(),
        }
        qdrant_start = time.perf_counter()
        self.qdrant.upsert_embedding(track_embedding, payload=payload)
        self._add_ms("qdrant_ms", qdrant_start)
        track.metadata["mean_embedding_upserted"] = True

    def _upsert_unknown_capture_embeddings(
        self,
        track: Track,
        person_payload: dict[str, object],
        source: str,
    ) -> None:
        person_id = person_payload.get("person_id")
        if not person_id or person_payload.get("person_type") != "UNKNOWN":
            return
        metadata_key = f"unknown_support_upserted:{person_id}"
        if track.metadata.get(metadata_key):
            return
        existing = self.qdrant.list_person_vectors(str(person_id), limit=self.settings.unknown_vector_max_count + 1)
        remaining = max(self.settings.unknown_vector_max_count - len(existing), 0)
        if remaining <= 0:
            track.metadata[metadata_key] = True
            return
        captures = [
            capture
            for capture in track.best_captures
            if capture.embedding is not None and capture.quality.get("quality_score", 0.0) >= self.settings.min_quality_score
        ]
        if not captures:
            return
        limit = min(self.settings.unknown_extra_capture_vectors, remaining)
        qdrant_start = time.perf_counter()
        for capture in captures[:limit]:
            self.qdrant.upsert_embedding(
                capture.embedding,
                payload={
                    "person_id": person_id,
                    "person_code": person_payload.get("person_code"),
                    "person_name": person_payload.get("person_name"),
                    "person_type": person_payload.get("person_type"),
                    "capture_id": capture.capture_id,
                    "track_id": track.db_id,
                    "camera_id": self.camera_code,
                    "quality_score": capture.quality.get("quality_score"),
                    "source": source,
                    "created_at": utc_iso(),
                },
            )
        self._add_ms("qdrant_ms", qdrant_start)
        track.metadata[metadata_key] = True

    def _filter_detections(self, frame: np.ndarray, detections: list[FaceDetection]) -> tuple[list[FaceDetection], list[FaceDetection]]:
        accepted: list[FaceDetection] = []
        rejected: list[FaceDetection] = []
        for detection in detections:
            if self.roi_polygon and not bbox_center_inside_roi(detection.bbox, self.roi_polygon):
                detection.reject_reason = "outside_roi"
                rejected.append(detection)
                continue
            q_start = time.perf_counter()
            quality = self.quality.score(frame, detection.bbox, detection.landmarks_5, detection.det_score)
            self._add_ms("quality_ms", q_start)
            detection.quality_result = quality
            reason = self._passes_quality_gate(detection, quality)
            detection.reject_reason = reason
            if reason is None:
                accepted.append(detection)
            else:
                rejected.append(detection)
        accepted.sort(key=lambda det: det.quality_result.quality_score if det.quality_result else 0.0, reverse=True)
        if self.settings.max_faces_per_frame > 0 and len(accepted) > self.settings.max_faces_per_frame:
            overflow = accepted[self.settings.max_faces_per_frame :]
            for detection in overflow:
                detection.reject_reason = "max_faces_per_frame"
            rejected.extend(overflow)
            accepted = accepted[: self.settings.max_faces_per_frame]
        return accepted, rejected

    def _passes_quality_gate(self, detection: FaceDetection, quality: object) -> str | None:
        min_side = min(detection.width, detection.height)
        if min_side < self.settings.min_face_size:
            return "too_small"
        if quality.quality_score < self.settings.min_quality_score:
            return "low_quality"
        if quality.pose_score < self.settings.min_pose_score:
            return "low_pose"
        if quality.landmark_score < self.settings.min_landmark_score:
            return "bad_landmark"
        if quality.sharpness_score < self.settings.min_sharpness_score:
            return "low_sharpness"
        if quality.brightness_score < self.settings.min_brightness_score:
            return "bad_brightness"
        return None

    def _reject_counts(self, rejected: list[FaceDetection]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for detection in rejected:
            key = detection.reject_reason or "unknown"
            counts[key] = counts.get(key, 0) + 1
        return counts

    def _time_block(self, key: str, fn):
        started = time.perf_counter()
        try:
            return fn()
        finally:
            self._add_ms(key, started)

    def _add_ms(self, key: str, started: float) -> None:
        if not self._frame_metrics:
            return
        self._frame_metrics[key] = self._frame_metrics.get(key, 0.0) + (time.perf_counter() - started) * 1000.0

    def _providers(self) -> dict[str, list[str]]:
        return {
            "onnxruntime": list(getattr(self.backend, "providers", []) or []),
            "recognizer": list(getattr(self.direct_recognizer, "providers", []) or []),
        }

    def _draw_tracks(self) -> Iterable[DrawTrack]:
        for track in self.tracker.active_tracks:
            yield DrawTrack(
                track_code=track.code,
                bbox=track.bbox,
                label=track.label,
                quality=track.best_quality,
                similarity=track.confirmed_similarity,
                missed_frames=track.missed_frames,
            )
