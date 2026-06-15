from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Any

from app.config import Settings
from app.storage.db import Database

LOGGER = logging.getLogger(__name__)


class Repository:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db = Database(settings)
        self.db.connect()
        self._fallback_person_seq = 1
        self._fallback_known_seq = 1
        self._fallback_cameras: dict[str, str] = {}

    @property
    def available(self) -> bool:
        return self.db.available

    def health(self) -> str:
        return "ok" if self.available else "unavailable"

    def get_or_create_camera(
        self,
        camera_code: str,
        name: str | None = None,
        site_name: str | None = None,
        location: str | None = None,
        direction: str = "UNKNOWN",
        source_url: str | None = None,
    ) -> str:
        if not self.available:
            return self._fallback_cameras.setdefault(camera_code, camera_code)
        from app.storage.models import Camera

        with self.db.session() as session:
            camera = session.query(Camera).filter(Camera.camera_code == camera_code).one_or_none()
            if camera is None:
                camera = Camera(
                    camera_code=camera_code,
                    name=name,
                    site_name=site_name,
                    location=location,
                    direction=direction,
                    source_url=source_url,
                )
                session.add(camera)
                session.flush()
            else:
                camera.name = name or camera.name
                camera.site_name = site_name or camera.site_name
                camera.location = location or camera.location
                camera.source_url = source_url or camera.source_url
            return camera.id

    def next_person_code(self, prefix: str) -> str:
        if not self.available:
            if prefix == "UNKNOWN":
                value = self._fallback_person_seq
                self._fallback_person_seq += 1
            else:
                value = self._fallback_known_seq
                self._fallback_known_seq += 1
            return f"{prefix}_{value:06d}"
        from app.storage.models import Person

        with self.db.session() as session:
            count = session.query(Person).filter(Person.display_code.like(f"{prefix}_%")).count()
            return f"{prefix}_{count + 1:06d}"

    def create_person(
        self,
        display_code: str,
        name: str | None = None,
        person_type: str = "UNKNOWN",
        group_type: str = "UNKNOWN",
        status: str = "ACTIVE",
    ) -> dict[str, Any]:
        if not self.available:
            return {
                "id": str(uuid.uuid4()),
                "display_code": display_code,
                "name": name,
                "person_type": person_type,
                "group_type": group_type,
                "status": status,
            }
        from app.storage.models import Person

        with self.db.session() as session:
            person = session.query(Person).filter(Person.display_code == display_code).one_or_none()
            if person is None:
                person = Person(
                    display_code=display_code,
                    name=name,
                    person_type=person_type,
                    group_type=group_type,
                    status=status,
                )
                session.add(person)
                session.flush()
            return self._person_dict(person)

    def get_person(self, person_id: str | None) -> dict[str, Any] | None:
        if not self.available or not person_id:
            return None
        from app.storage.models import Person

        with self.db.session() as session:
            person = session.get(Person, person_id)
            return self._person_dict(person) if person is not None else None

    def get_person_by_display_code(self, display_code: str | None) -> dict[str, Any] | None:
        if not self.available or not display_code:
            return None
        from app.storage.models import Person

        with self.db.session() as session:
            person = session.query(Person).filter(Person.display_code == display_code).one_or_none()
            return self._person_dict(person) if person is not None else None

    def create_track(
        self,
        track_code: str,
        camera_db_id: str | None,
        source_type: str,
        source_name: str | None,
        start_time: datetime,
        frame_start: int,
    ) -> str | None:
        if not self.available:
            return str(uuid.uuid4())
        from app.storage.models import Track

        with self.db.session() as session:
            row = Track(
                track_code=track_code,
                camera_id=camera_db_id,
                source_type=source_type,
                source_name=source_name,
                start_time=start_time,
                frame_start=frame_start,
                status="CHECKING",
                final_label="checking...",
            )
            session.add(row)
            session.flush()
            return row.id

    def update_track_final(
        self,
        track_id: str | None,
        end_time: datetime,
        frame_end: int,
        final_person_id: str | None,
        final_label: str,
        final_similarity: float | None,
        status: str,
        best_capture_id: str | None = None,
    ) -> None:
        if not self.available or not track_id:
            return
        from app.storage.models import Person, Track

        with self.db.session() as session:
            row = session.get(Track, track_id)
            if row is None:
                return
            if final_person_id and session.get(Person, final_person_id) is None:
                LOGGER.warning("Ignoring missing final_person_id=%s for track_id=%s", final_person_id, track_id)
                final_person_id = None
            row.end_time = end_time
            row.frame_end = frame_end
            row.final_person_id = final_person_id
            row.final_label = final_label
            row.final_similarity = final_similarity
            row.status = status
            row.best_capture_id = best_capture_id

    def create_capture(
        self,
        track_id: str | None,
        camera_id: str | None,
        person_id: str | None,
        timestamp: datetime,
        frame_index: int,
        bbox: list[float],
        det_score: float,
        quality: dict[str, float],
        crop_path: str | None,
        aligned_path: str | None,
        embedding_id: str | None = None,
    ) -> str | None:
        if not self.available:
            return str(uuid.uuid4())
        from app.storage.models import FaceCapture, Person

        with self.db.session() as session:
            if person_id and session.get(Person, person_id) is None:
                LOGGER.warning("Ignoring missing capture person_id=%s for track_id=%s", person_id, track_id)
                person_id = None
            row = FaceCapture(
                track_id=track_id,
                camera_id=camera_id,
                person_id=person_id,
                timestamp=timestamp,
                frame_index=frame_index,
                bbox_x1=float(bbox[0]),
                bbox_y1=float(bbox[1]),
                bbox_x2=float(bbox[2]),
                bbox_y2=float(bbox[3]),
                det_score=det_score,
                quality_score=quality.get("quality_score"),
                sharpness_score=quality.get("sharpness_score"),
                brightness_score=quality.get("brightness_score"),
                size_score=quality.get("size_score"),
                pose_score=quality.get("pose_score"),
                landmark_score=quality.get("landmark_score"),
                crop_path=crop_path,
                aligned_path=aligned_path,
                embedding_id=embedding_id,
            )
            session.add(row)
            session.flush()
            return row.id

    def create_event(
        self,
        event_type: str,
        camera_id: str | None,
        track_id: str | None,
        person_id: str | None,
        timestamp: datetime,
        frame_index: int | None,
        label: str | None,
        similarity: float | None = None,
        image_path: str | None = None,
        video_path: str | None = None,
        message: str | None = None,
    ) -> str | None:
        if not self.available:
            LOGGER.info("event=%s label=%s message=%s", event_type, label, message)
            return str(uuid.uuid4())
        from app.storage.models import FaceEvent, Person

        with self.db.session() as session:
            if person_id and session.get(Person, person_id) is None:
                LOGGER.warning("Ignoring missing event person_id=%s for track_id=%s", person_id, track_id)
                person_id = None
            row = FaceEvent(
                event_type=event_type,
                camera_id=camera_id,
                track_id=track_id,
                person_id=person_id,
                timestamp=timestamp,
                frame_index=frame_index,
                label=label,
                similarity=similarity,
                image_path=image_path,
                video_path=video_path,
                message=message,
            )
            session.add(row)
            session.flush()
            return row.id

    def list_persons(self, person_type: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        if not self.available:
            return []
        from app.storage.models import Person

        with self.db.session() as session:
            query = session.query(Person)
            if person_type:
                query = query.filter(Person.person_type == person_type)
            return [self._person_dict(row) for row in query.order_by(Person.created_at.desc()).limit(limit).all()]

    def list_identity_summaries(self, person_type: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        if not self.available:
            return []
        from sqlalchemy import func, or_
        from app.storage.models import FaceCapture, FaceEvent, Person, Track

        with self.db.session() as session:
            query = session.query(Person)
            if person_type:
                query = query.filter(Person.person_type == person_type)
            persons = query.order_by(Person.created_at.desc()).limit(limit).all()
            summaries: list[dict[str, Any]] = []
            for person in persons:
                track_ids = [
                    row[0]
                    for row in session.query(Track.id)
                    .filter(Track.final_person_id == person.id)
                    .all()
                ]
                capture_filter = FaceCapture.person_id == person.id
                if track_ids:
                    capture_filter = or_(capture_filter, FaceCapture.track_id.in_(track_ids))
                first_seen = session.query(func.min(FaceCapture.timestamp)).filter(capture_filter).scalar()
                last_seen = session.query(func.max(FaceCapture.timestamp)).filter(capture_filter).scalar()
                item = self._person_dict(person)
                item.update(
                    {
                        "track_count": len(track_ids),
                        "capture_count": session.query(FaceCapture.id).filter(capture_filter).distinct().count(),
                        "event_count": session.query(FaceEvent.id).filter(FaceEvent.person_id == person.id).count(),
                        "first_seen": first_seen.isoformat() if first_seen else None,
                        "last_seen": last_seen.isoformat() if last_seen else None,
                    }
                )
                summaries.append(item)
            return summaries

    def list_identity_captures(self, person_id: str, limit: int = 60) -> list[dict[str, Any]]:
        if not self.available:
            return []
        from sqlalchemy import or_
        from app.storage.models import FaceCapture, Track

        with self.db.session() as session:
            rows = (
                session.query(FaceCapture, Track)
                .outerjoin(Track, FaceCapture.track_id == Track.id)
                .filter(or_(FaceCapture.person_id == person_id, Track.final_person_id == person_id))
                .order_by(FaceCapture.quality_score.desc().nullslast(), FaceCapture.timestamp.desc())
                .limit(limit)
                .all()
            )
            captures: list[dict[str, Any]] = []
            seen: set[str] = set()
            for capture, track in rows:
                if capture.id in seen:
                    continue
                seen.add(capture.id)
                item = self._capture_dict(capture)
                item.update(
                    {
                        "track_id": capture.track_id,
                        "track_code": track.track_code if track else None,
                        "track_status": track.status if track else None,
                        "track_label": track.final_label if track else None,
                        "track_similarity": track.final_similarity if track else None,
                        "timestamp": capture.timestamp.isoformat() if capture.timestamp else None,
                        "created_at": capture.created_at.isoformat() if capture.created_at else None,
                    }
                )
                captures.append(item)
            return captures

    def update_person(self, person_id: str, fields: dict[str, Any]) -> dict[str, Any] | None:
        if not self.available:
            return None
        from app.storage.models import Person

        with self.db.session() as session:
            person = session.get(Person, person_id)
            if person is None:
                return None
            for key in ["name", "person_type", "group_type", "status"]:
                if key in fields and fields[key] is not None:
                    setattr(person, key, fields[key])
            session.flush()
            return self._person_dict(person)

    def merge_person_into(self, source_person_id: str, target_person_id: str, merged_name: str | None = None) -> dict[str, int]:
        if not self.available or source_person_id == target_person_id:
            return {"captures": 0, "tracks": 0, "events": 0}
        from app.storage.models import FaceCapture, FaceEvent, Person, Track

        with self.db.session() as session:
            source = session.get(Person, source_person_id)
            target = session.get(Person, target_person_id)
            if source is None or target is None:
                return {"captures": 0, "tracks": 0, "events": 0}

            captures = (
                session.query(FaceCapture)
                .filter(FaceCapture.person_id == source_person_id)
                .update({"person_id": target_person_id}, synchronize_session=False)
            )
            tracks = (
                session.query(Track)
                .filter(Track.final_person_id == source_person_id)
                .update(
                    {
                        "final_person_id": target_person_id,
                        "final_label": target.name or target.display_code,
                    },
                    synchronize_session=False,
                )
            )
            events = (
                session.query(FaceEvent)
                .filter(FaceEvent.person_id == source_person_id)
                .update(
                    {
                        "person_id": target_person_id,
                        "label": target.name or target.display_code,
                    },
                    synchronize_session=False,
                )
            )
            source.name = merged_name or f"Merged into {target.name or target.display_code}"
            source.person_type = "MERGED"
            source.group_type = target.group_type or source.group_type
            source.status = "MERGED"
            session.flush()
            return {"captures": int(captures), "tracks": int(tracks), "events": int(events)}

    def list_events(
        self,
        camera_code_or_id: str | None = None,
        person_id: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if not self.available:
            return []
        from app.storage.models import Camera, FaceEvent

        with self.db.session() as session:
            query = session.query(FaceEvent)
            if camera_code_or_id:
                camera = session.query(Camera).filter(Camera.camera_code == camera_code_or_id).one_or_none()
                query = query.filter(FaceEvent.camera_id == (camera.id if camera else camera_code_or_id))
            if person_id:
                query = query.filter(FaceEvent.person_id == person_id)
            if start_time:
                query = query.filter(FaceEvent.timestamp >= start_time)
            if end_time:
                query = query.filter(FaceEvent.timestamp <= end_time)
            return [self._event_dict(row) for row in query.order_by(FaceEvent.timestamp.desc()).limit(limit).all()]

    def get_track_detail(self, track_id: str) -> dict[str, Any] | None:
        if not self.available:
            return None
        from app.storage.models import FaceCapture, FaceEvent, Track

        with self.db.session() as session:
            row = session.get(Track, track_id)
            if row is None:
                return None
            captures = session.query(FaceCapture).filter(FaceCapture.track_id == track_id).order_by(FaceCapture.quality_score.desc()).all()
            events = session.query(FaceEvent).filter(FaceEvent.track_id == track_id).order_by(FaceEvent.timestamp.asc()).all()
            return {
                "id": row.id,
                "track_code": row.track_code,
                "status": row.status,
                "final_label": row.final_label,
                "final_similarity": row.final_similarity,
                "frame_start": row.frame_start,
                "frame_end": row.frame_end,
                "captures": [self._capture_dict(c) for c in captures],
                "events": [self._event_dict(e) for e in events],
            }

    def _person_dict(self, row: Any) -> dict[str, Any]:
        return {
            "id": row.id,
            "display_code": row.display_code,
            "name": row.name,
            "person_type": row.person_type,
            "group_type": row.group_type,
            "status": row.status,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        }

    def _event_dict(self, row: Any) -> dict[str, Any]:
        return {
            "id": row.id,
            "event_type": row.event_type,
            "camera_id": row.camera_id,
            "track_id": row.track_id,
            "person_id": row.person_id,
            "timestamp": row.timestamp.isoformat() if row.timestamp else None,
            "frame_index": row.frame_index,
            "label": row.label,
            "similarity": row.similarity,
            "image_path": row.image_path,
            "video_path": row.video_path,
            "message": row.message,
        }

    def _capture_dict(self, row: Any) -> dict[str, Any]:
        return {
            "id": row.id,
            "frame_index": row.frame_index,
            "quality_score": row.quality_score,
            "crop_path": row.crop_path,
            "aligned_path": row.aligned_path,
            "embedding_id": row.embedding_id,
            "bbox": [row.bbox_x1, row.bbox_y1, row.bbox_x2, row.bbox_y2],
        }
