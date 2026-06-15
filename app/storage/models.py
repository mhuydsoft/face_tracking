from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import declarative_base, relationship


Base = declarative_base()


def new_id() -> str:
    return str(uuid.uuid4())


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


class TimestampMixin:
    created_at = Column(DateTime(timezone=True), default=now_utc, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=now_utc, onupdate=now_utc, nullable=False)


class Person(Base, TimestampMixin):
    __tablename__ = "persons"

    id = Column(String, primary_key=True, default=new_id)
    display_code = Column(String, unique=True, index=True, nullable=False)
    name = Column(String, nullable=True)
    person_type = Column(String, default="UNKNOWN", index=True, nullable=False)
    group_type = Column(String, default="UNKNOWN", nullable=False)
    status = Column(String, default="ACTIVE", nullable=False)


class Camera(Base, TimestampMixin):
    __tablename__ = "cameras"

    id = Column(String, primary_key=True, default=new_id)
    camera_code = Column(String, unique=True, index=True, nullable=False)
    name = Column(String, nullable=True)
    site_name = Column(String, nullable=True)
    location = Column(String, nullable=True)
    direction = Column(String, default="UNKNOWN", nullable=False)
    source_url = Column(Text, nullable=True)


class Track(Base, TimestampMixin):
    __tablename__ = "tracks"

    id = Column(String, primary_key=True, default=new_id)
    track_code = Column(String, index=True, nullable=False)
    camera_id = Column(String, ForeignKey("cameras.id"), nullable=True)
    source_type = Column(String, nullable=False)
    source_name = Column(String, nullable=True)
    start_time = Column(DateTime(timezone=True), nullable=False)
    end_time = Column(DateTime(timezone=True), nullable=True)
    frame_start = Column(Integer, nullable=False)
    frame_end = Column(Integer, nullable=True)
    final_person_id = Column(String, ForeignKey("persons.id"), nullable=True)
    final_label = Column(String, nullable=True)
    final_similarity = Column(Float, nullable=True)
    status = Column(String, default="CHECKING", nullable=False)
    best_capture_id = Column(String, nullable=True)

    camera = relationship("Camera")
    final_person = relationship("Person")


class FaceCapture(Base):
    __tablename__ = "face_captures"

    id = Column(String, primary_key=True, default=new_id)
    track_id = Column(String, ForeignKey("tracks.id"), nullable=True, index=True)
    camera_id = Column(String, ForeignKey("cameras.id"), nullable=True, index=True)
    person_id = Column(String, ForeignKey("persons.id"), nullable=True, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    frame_index = Column(Integer, nullable=False)
    bbox_x1 = Column(Float, nullable=False)
    bbox_y1 = Column(Float, nullable=False)
    bbox_x2 = Column(Float, nullable=False)
    bbox_y2 = Column(Float, nullable=False)
    det_score = Column(Float, nullable=True)
    quality_score = Column(Float, nullable=True)
    sharpness_score = Column(Float, nullable=True)
    brightness_score = Column(Float, nullable=True)
    size_score = Column(Float, nullable=True)
    pose_score = Column(Float, nullable=True)
    landmark_score = Column(Float, nullable=True)
    crop_path = Column(Text, nullable=True)
    aligned_path = Column(Text, nullable=True)
    embedding_id = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), default=now_utc, nullable=False)


class FaceEvent(Base):
    __tablename__ = "face_events"

    id = Column(String, primary_key=True, default=new_id)
    event_type = Column(String, index=True, nullable=False)
    camera_id = Column(String, ForeignKey("cameras.id"), nullable=True, index=True)
    track_id = Column(String, ForeignKey("tracks.id"), nullable=True, index=True)
    person_id = Column(String, ForeignKey("persons.id"), nullable=True, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    frame_index = Column(Integer, nullable=True)
    label = Column(String, nullable=True)
    similarity = Column(Float, nullable=True)
    image_path = Column(Text, nullable=True)
    video_path = Column(Text, nullable=True)
    message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=now_utc, nullable=False)
