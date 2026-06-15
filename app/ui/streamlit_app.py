from __future__ import annotations

import sys
import time
import base64
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import PRESETS, load_settings
from app.models.face_quality import FaceQualityScorer
from app.models.face_recognizer import FaceRecognizer, OnnxFaceRecognizer
from app.models.insightface_backend import InsightFaceBackend
from app.pipeline.face_pipeline import FacePipeline
from app.pipeline.realtime_session import StreamlitRealtimeSession
from app.storage.qdrant_store import QdrantStore
from app.storage.repository import Repository
from app.utils.alignment import norm_crop
from app.utils.logging_utils import setup_logging
from app.utils.roi import get_camera_roi, load_roi_config, save_roi_config, set_camera_roi
from app.utils.time_utils import utc_iso


UPLOAD_DIR = Path("data/videos/uploads")
ROI_SNAPSHOT_DIR = Path("data/roi_snapshots")
roi_canvas = components.declare_component(
    "roi_canvas",
    path=str(PROJECT_ROOT / "app" / "ui" / "roi_canvas_component"),
)


def main() -> None:
    st.set_page_config(page_title="Face CCTV POC", layout="wide")
    st.title("Face CCTV POC")

    preset = st.sidebar.selectbox("Preset", list(PRESETS.keys()), index=1)
    camera_id = st.sidebar.text_input("Camera ID", value="CAM_STREAMLIT")
    camera_name = st.sidebar.text_input("Camera name", value="Streamlit Camera")
    settings = load_settings(preset=preset)
    setup_logging(settings.logs_dir)

    mode = st.sidebar.radio("Mode", ["Upload video", "Realtime camera / RTSP", "Persons / ROI"])
    if mode == "Upload video":
        video_upload_view(settings, camera_id, camera_name)
    elif mode == "Realtime camera / RTSP":
        realtime_view(settings, camera_id, camera_name)
    else:
        admin_view(settings, camera_id)

    st.sidebar.divider()
    quick_stats(settings)


def video_upload_view(settings, camera_id: str, camera_name: str) -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    uploaded = st.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv"])
    output_name = st.text_input("Output name", value="")
    preview_every = st.slider("Preview every N processed frames", min_value=1, max_value=20, value=3)
    process = st.button("Process video", type="primary", disabled=uploaded is None)

    if uploaded is None:
        return

    safe_name = Path(uploaded.name).name
    input_path = UPLOAD_DIR / safe_name
    input_path.write_bytes(uploaded.getbuffer())
    st.video(input_path.read_bytes())

    if not process:
        return

    output_path = None
    if output_name.strip():
        output_path = str(Path(settings.annotated_video_dir) / output_name.strip())

    result = process_video_live(
        settings=settings,
        input_path=str(input_path),
        camera_id=camera_id,
        camera_name=camera_name,
        output_path=output_path,
        preview_every=preview_every,
    )
    if result is None:
        return

    st.success("Done")
    col1, col2, col3 = st.columns(3)
    col1.metric("Frames read", result.frames_read)
    col2.metric("Frames processed", result.frames_processed)
    col3.metric("Output", Path(result.output_path or "").name)

    if result.output_path and Path(result.output_path).exists():
        output_file = Path(result.output_path)
        st.video(output_file.read_bytes())
        st.download_button(
            "Download annotated video",
            data=output_file.read_bytes(),
            file_name=output_file.name,
            mime="video/mp4",
        )


def realtime_view(settings, camera_id: str, camera_name: str) -> None:
    source_text = st.text_input("Source", value="0")
    duration = st.slider("Duration seconds", min_value=5, max_value=120, value=30, step=5)
    process_every = st.slider("Process every N frames", min_value=1, max_value=10, value=1)
    display_fps = st.slider("Display FPS", min_value=5, max_value=30, value=15, step=1)
    col_start, col_stop = st.columns(2)
    start = col_start.button("Start realtime preview", type="primary")
    stop = col_stop.button("Stop realtime preview")

    frame_slot = st.empty()
    metric_cols = st.columns(6)
    detail_slot = st.empty()
    status_slot = st.empty()

    session_key = "realtime_session"
    config_key = "realtime_session_config"
    config = _realtime_config(settings, source_text, camera_id, camera_name, process_every)
    existing_session = st.session_state.get(session_key)

    if stop and existing_session is not None:
        existing_session.stop()
        st.session_state.pop(session_key, None)
        st.session_state.pop(config_key, None)
        st.info("Realtime preview stopped.")
        return

    if not start:
        return

    if existing_session is not None and st.session_state.get(config_key) != config:
        existing_session.stop()
        existing_session = None

    if existing_session is None or not existing_session.is_running():
        existing_session = StreamlitRealtimeSession(
            settings=settings,
            source=_parse_source(source_text),
            camera_id=camera_id,
            camera_name=camera_name,
            site_name="Streamlit Demo",
            process_every=process_every,
        )
        existing_session.start()
        st.session_state[session_key] = existing_session
        st.session_state[config_key] = config

    _render_realtime_preview(
        session=existing_session,
        duration=duration,
        display_fps=display_fps,
        frame_slot=frame_slot,
        metric_cols=metric_cols,
        detail_slot=detail_slot,
        status_slot=status_slot,
    )


def _render_realtime_preview(
    session: StreamlitRealtimeSession,
    duration: int,
    display_fps: int,
    frame_slot,
    metric_cols,
    detail_slot,
    status_slot,
) -> None:
    started = time.monotonic()
    delay = 1.0 / max(float(display_fps), 1.0)
    last_snapshot = None

    try:
        while time.monotonic() - started < duration:
            snapshot = session.read_snapshot()
            last_snapshot = snapshot
            if snapshot.frame is not None:
                rgb = cv2.cvtColor(snapshot.frame, cv2.COLOR_BGR2RGB)
                frame_slot.image(rgb, channels="RGB", use_container_width=True)
            if snapshot.metrics:
                render_metrics(metric_cols, snapshot.metrics)
            if snapshot.detail:
                detail_slot.caption(snapshot.detail)
            if snapshot.last_error:
                status_slot.warning(snapshot.last_error)
            else:
                status_slot.caption(
                    f"source_open={snapshot.source_opened} | frame={snapshot.frame_index} | "
                    f"displayed={snapshot.displayed_frames} | processed={snapshot.processed_frames} | "
                    f"dropped={snapshot.dropped_frames}"
                )
            if not snapshot.running and snapshot.last_error:
                break
            time.sleep(delay)
    finally:
        session.stop()
        st.session_state.pop("realtime_session", None)
        st.session_state.pop("realtime_session_config", None)

    if last_snapshot is None:
        st.warning("No frame received from source.")
        return
    st.success(
        "Stopped. "
        f"Last frame: {last_snapshot.frame_index}, "
        f"processed: {last_snapshot.processed_frames}, "
        f"displayed: {last_snapshot.displayed_frames}, "
        f"dropped: {last_snapshot.dropped_frames}"
    )


def _realtime_config(settings, source_text: str, camera_id: str, camera_name: str, process_every: int) -> tuple:
    return (
        source_text,
        camera_id,
        camera_name,
        settings.use_gpu,
        settings.det_size,
        settings.process_fps,
        settings.recognition_interval_frames,
        settings.max_faces_per_frame,
        process_every,
    )


def process_video_live(
    settings,
    input_path: str,
    camera_id: str,
    camera_name: str,
    output_path: str | None,
    preview_every: int,
):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        st.error(f"Cannot open video: {input_path}")
        return None

    fps = float(cap.get(cv2.CAP_PROP_FPS) or settings.process_fps or 8)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    output_path = output_path or str(Path(settings.annotated_video_dir) / f"{Path(input_path).stem}_annotated.mp4")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), max(fps, 1.0), (width, height))
    if not writer.isOpened():
        cap.release()
        st.error(f"Cannot create output video: {output_path}")
        return None

    pipeline = FacePipeline(
        settings=settings,
        camera_id=camera_id,
        camera_name=camera_name,
        site_name="Streamlit Demo",
        source_type="VIDEO",
        source_name=input_path,
    )
    stride = max(1, settings.frame_skip, round(fps / settings.process_fps) if fps > 0 and settings.process_fps > 0 else 1)

    progress = st.progress(0.0)
    frame_slot = st.empty()
    metric_cols = st.columns(6)
    detail_slot = st.empty()
    status_slot = st.empty()
    frames_read = 0
    frames_processed = 0
    last_annotated = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames_read += 1
            frame_index = frames_read - 1
            if frame_index % stride == 0:
                result = pipeline.process_frame(frame, frame_index)
                annotated = result.annotated_frame
                last_annotated = annotated
                frames_processed += 1
                if frames_processed % preview_every == 0:
                    frame_slot.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                    render_metrics(metric_cols, result.metrics)
                    detail_slot.caption(format_rejects(result.metrics))
            else:
                annotated = pipeline.annotate_frame(frame)
            writer.write(annotated)
            if frame_count:
                progress.progress(min(frames_read / frame_count, 1.0))
            status_slot.write(f"Frame {frames_read}/{frame_count or '?'} | processed {frames_processed} | stride {stride}")
    finally:
        pipeline.close(video_path=output_path)
        writer.release()
        cap.release()

    if last_annotated is not None:
        frame_slot.image(cv2.cvtColor(last_annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
    progress.progress(1.0)

    class Result:
        pass

    result = Result()
    result.frames_read = frames_read
    result.frames_processed = frames_processed
    result.output_path = output_path
    return result


def render_metrics(cols, metrics: dict) -> None:
    cols[0].metric("Total", f"{metrics.get('total_frame_ms', 0.0):.0f} ms")
    cols[1].metric("Det", f"{metrics.get('det_ms', 0.0):.0f} ms")
    cols[2].metric("Emb", f"{metrics.get('embedding_ms', 0.0):.0f} ms")
    cols[3].metric("Faces", f"{metrics.get('accepted_faces', 0)}/{metrics.get('faces_per_frame', 0)}")
    cols[4].metric("Reject", metrics.get("rejected_faces", 0))
    cols[5].metric("FPS", f"{metrics.get('processed_fps', 0.0):.1f}")


def format_rejects(metrics: dict) -> str:
    rejects = metrics.get("reject_reasons") or {}
    providers = metrics.get("providers") or {}
    reject_text = ", ".join(f"{key}: {value}" for key, value in rejects.items()) or "none"
    recognizer = ", ".join(providers.get("recognizer") or []) or "unknown"
    return f"reject reasons: {reject_text} | recognizer provider: {recognizer}"


def quick_stats(settings) -> None:
    repo = Repository(settings)
    persons = repo.list_persons(limit=5)
    st.sidebar.metric("Recent persons", len(persons))
    if persons:
        with st.sidebar.expander("Last persons"):
            for person in persons:
                label = person.get("name") or person.get("display_code")
                st.write(label)


def admin_view(settings, camera_id: str) -> None:
    tab_roi, tab_register, tab_identities, tab_unknowns = st.tabs(["ROI", "Register person", "Identities", "Unknowns"])
    with tab_roi:
        roi_view(camera_id)
    with tab_register:
        register_person_view(settings)
    with tab_identities:
        identities_view(settings)
    with tab_unknowns:
        unknowns_view(settings)


def roi_view(camera_id: str) -> None:
    st.subheader("Camera ROI")
    raw_roi = load_roi_config().get(camera_id) or {}
    current = _sanitize_polygon(raw_roi.get("polygon") or [])
    roi_enabled = bool(raw_roi.get("enabled", bool(current)))
    draft_key = f"roi_draft_{camera_id}"
    if draft_key not in st.session_state:
        st.session_state[draft_key] = current
    st.caption(f"ROI status: {'enabled' if roi_enabled else 'disabled'}")

    source_text = st.text_input("Snapshot source", value=st.session_state.get("roi_source", "0"))
    st.session_state["roi_source"] = source_text
    snapshot_path = _roi_snapshot_path(camera_id)
    col_capture, col_clear_snapshot = st.columns([1, 1])
    if col_capture.button("Capture frame", type="primary"):
        captured = _capture_roi_snapshot(source_text, snapshot_path)
        if captured:
            st.session_state["roi_snapshot_path"] = str(captured)
            st.success("Snapshot captured.")
        else:
            st.error(f"Cannot capture frame from: {source_text}")
    if col_clear_snapshot.button("Clear snapshot"):
        st.session_state.pop("roi_snapshot_path", None)
        if snapshot_path.exists():
            snapshot_path.unlink()
        st.info("Snapshot cleared.")

    active_snapshot = Path(st.session_state.get("roi_snapshot_path") or snapshot_path)
    drawn_polygon = current
    if active_snapshot.exists():
        image = cv2.imread(str(active_snapshot))
        if image is None:
            st.warning("Saved snapshot cannot be opened. Capture a new frame.")
        else:
            height, width = image.shape[:2]
            draft_polygon = st.session_state.get(draft_key) or current
            value = roi_canvas(
                image_data=_image_data_url(active_snapshot),
                image_width=width,
                image_height=height,
                polygon=draft_polygon,
                display_width=min(width, 1100),
                key=f"roi_canvas_{camera_id}_{active_snapshot.stat().st_mtime_ns}",
                default={"polygon": draft_polygon},
            )
            drawn_polygon = draft_polygon
            if isinstance(value, dict):
                drawn_polygon = _sanitize_polygon(value.get("polygon") or [])
                st.session_state[draft_key] = drawn_polygon
    else:
        st.info("Capture a frame first, then click on the image to add ROI points and drag points to adjust.")

    with st.expander("Coordinates"):
        text = st.text_area("ROI polygon", value=_polygon_to_text(drawn_polygon), height=140)

    col1, col2, col3 = st.columns(3)
    if col1.button("Save ROI"):
        polygon = _parse_roi_text(text)
        if len(polygon) < 3:
            st.error("ROI needs at least 3 points.")
        else:
            set_camera_roi(camera_id, polygon, enabled=True)
            st.session_state[draft_key] = polygon
            st.success("ROI saved. Restart realtime preview to apply it.")
    if col2.button("Disable ROI"):
        set_camera_roi(camera_id, current, enabled=False)
        st.success("ROI disabled. Restart realtime preview to apply it.")
    if col3.button("Clear ROI"):
        config = load_roi_config()
        config.pop(camera_id, None)
        save_roi_config(config)
        st.session_state[draft_key] = []
        st.success("ROI cleared. Restart realtime preview to apply it.")
    if current:
        st.json({"camera_id": camera_id, "polygon": current})


def _roi_snapshot_path(camera_id: str) -> Path:
    safe_id = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in camera_id)
    return ROI_SNAPSHOT_DIR / f"{safe_id}.jpg"


def _capture_roi_snapshot(source_text: str, output_path: Path) -> Path | None:
    source = _parse_source(source_text)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        return None
    frame = None
    try:
        for _ in range(20):
            ok, candidate = cap.read()
            if ok and candidate is not None:
                frame = candidate
        if frame is None:
            return None
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), frame):
            return None
        return output_path
    finally:
        cap.release()


def _image_data_url(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{data}"


def _polygon_to_text(polygon: list[list[int]]) -> str:
    return "\n".join(f"{x},{y}" for x, y in polygon)


def _sanitize_polygon(raw_points) -> list[list[int]]:
    points: list[list[int]] = []
    for point in raw_points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            continue
        try:
            points.append([int(round(float(point[0]))), int(round(float(point[1])))])
        except (TypeError, ValueError):
            continue
    return points


def register_person_view(settings) -> None:
    st.subheader("Register known person")
    name = st.text_input("Name", value="")
    person_type = st.selectbox("Person type", ["KNOWN", "VIP", "BLACKLIST", "UNKNOWN"], index=0)
    group_type = st.selectbox("Group", ["STAFF", "VISITOR", "VIP", "BLACKLIST", "UNKNOWN"], index=0)
    uploads = st.file_uploader("Face images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    if st.button("Register", type="primary", disabled=not name.strip() or not uploads):
        repo = Repository(settings)
        person = repo.create_person(
            display_code=repo.next_person_code("PERSON"),
            name=name.strip(),
            person_type=person_type,
            group_type=group_type,
        )
        result = enroll_uploaded_images(settings, person, uploads)
        st.success(f"Registered {person['name']} with {result['enrolled']} embeddings. Skipped {result['skipped']} images.")


def unknowns_view(settings) -> None:
    st.subheader("Unknown persons")
    repo = Repository(settings)
    qdrant = QdrantStore(settings)
    persons = repo.list_persons(person_type="UNKNOWN", limit=100)
    if not persons:
        st.info("No unknown persons.")
        return
    options = {f"{p['display_code']} ({p['created_at']})": p for p in persons}
    selected_label = st.selectbox("Unknown", list(options.keys()))
    person = options[selected_label]
    events = repo.list_events(person_id=person["id"], limit=10)
    image_path = next((event.get("image_path") for event in events if event.get("image_path")), None)
    if image_path and Path(image_path).exists():
        st.image(str(image_path), caption=image_path, width=180)
    new_name = st.text_input("Rename to", value=person.get("name") or "")
    person_type = st.selectbox("New type", ["KNOWN", "VIP", "BLACKLIST", "UNKNOWN"], index=0, key="unknown_type")
    group_type = st.selectbox("New group", ["STAFF", "VISITOR", "VIP", "BLACKLIST", "UNKNOWN"], index=0, key="unknown_group")
    uploads = st.file_uploader("Additional face images", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="unknown_uploads")
    if st.button("Convert selected unknown", type="primary", disabled=not new_name.strip()):
        updated = repo.update_person(
            person["id"],
            {"name": new_name.strip(), "person_type": person_type, "group_type": group_type, "status": "ACTIVE"},
        )
        payload = {
            "person_name": new_name.strip(),
            "person_type": person_type,
            "person_code": person["display_code"],
        }
        qdrant.update_person_payload(person["id"], payload)
        enrolled = {"enrolled": 0, "skipped": 0}
        if uploads:
            enrolled = enroll_uploaded_images(settings, updated or person, uploads)
        st.success(f"Updated {person['display_code']} -> {new_name.strip()}. Added {enrolled['enrolled']} embeddings.")

    known_people = [
        item
        for item in repo.list_persons(limit=500)
        if item.get("person_type") not in {None, "UNKNOWN", "MERGED"} and item.get("status") == "ACTIVE"
    ]
    if known_people:
        st.divider()
        st.caption("Attach this unknown's embeddings to an existing person.")
        known_options = {f"{p.get('name') or p['display_code']} ({p['person_type']})": p for p in known_people}
        target_label = st.selectbox("Existing person", list(known_options.keys()))
        target = known_options[target_label]
        if st.button("Merge unknown into existing person"):
            qdrant.update_person_payload(
                person["id"],
                {
                    "person_id": target["id"],
                    "person_code": target["display_code"],
                    "person_name": target.get("name"),
                    "person_type": target["person_type"],
                    "source": "MERGED_UNKNOWN",
                },
            )
            repo.update_person(
                person["id"],
                {
                    "name": f"Merged into {target.get('name') or target['display_code']}",
                    "person_type": "MERGED",
                    "group_type": target.get("group_type") or "UNKNOWN",
                    "status": "MERGED",
                },
            )
            st.success(f"Merged {person['display_code']} embeddings into {target.get('name') or target['display_code']}.")


def identities_view(settings) -> None:
    st.subheader("Identity gallery")
    repo = Repository(settings)
    qdrant = QdrantStore(settings)

    filter_label = st.selectbox("Identity type", ["ALL", "KNOWN", "UNKNOWN", "MERGED", "VIP", "BLACKLIST"], index=0)
    active_only = st.checkbox("Active only", value=True)
    person_type = None if filter_label == "ALL" else filter_label
    persons = repo.list_identity_summaries(person_type=person_type, limit=500)
    if active_only:
        persons = [person for person in persons if person.get("status") in {None, "ACTIVE", "MERGED"}]
    if not persons:
        st.info("No identities found.")
        return

    options = {
        _identity_label(person): person
        for person in persons
    }
    selected = st.selectbox("Identity", list(options.keys()))
    person = options[selected]
    vectors = qdrant.list_person_vectors(person["id"], limit=500)
    captures = repo.list_identity_captures(person["id"], limit=80)
    events = repo.list_events(person_id=person["id"], limit=50)

    cols = st.columns(5)
    cols[0].metric("Tracks", person.get("track_count", 0))
    cols[1].metric("Captures", person.get("capture_count", 0))
    cols[2].metric("Vectors", len(vectors))
    cols[3].metric("Events", person.get("event_count", 0))
    cols[4].metric("Type", person.get("person_type") or "-")

    st.caption(
        f"Code: {person['display_code']} | Name: {person.get('name') or '-'} | "
        f"First seen: {person.get('first_seen') or '-'} | Last seen: {person.get('last_seen') or '-'}"
    )

    source_counts = Counter(str(item.get("source") or "UNKNOWN") for item in vectors)
    if source_counts:
        st.write("Vector sources")
        st.dataframe(
            [{"source": source, "count": count} for source, count in source_counts.items()],
            use_container_width=True,
            hide_index=True,
        )

    images = _identity_images(captures, events, vectors)
    st.write(f"Images assigned to this identity: {len(images)}")
    if not images:
        st.info("No saved face images for this identity yet.")
        return

    max_images = st.slider("Images to show", min_value=6, max_value=80, value=min(24, max(6, len(images))), step=6)
    grid_cols = st.columns(6)
    for index, item in enumerate(images[:max_images]):
        with grid_cols[index % len(grid_cols)]:
            st.image(str(item["path"]), caption=item["caption"], use_container_width=True)


def _identity_label(person: dict) -> str:
    name = person.get("name") or person.get("display_code")
    return (
        f"{name} | {person.get('display_code')} | {person.get('person_type')} | "
        f"captures={person.get('capture_count', 0)} tracks={person.get('track_count', 0)}"
    )


def _identity_images(captures: list[dict], events: list[dict], vectors: list[dict]) -> list[dict[str, object]]:
    images: list[dict[str, object]] = []
    seen: set[str] = set()

    def add(path_value: str | None, caption: str) -> None:
        if not path_value:
            return
        path = Path(path_value)
        if not path.exists() or not path.is_file():
            return
        key = str(path.resolve())
        if key in seen:
            return
        seen.add(key)
        images.append({"path": path, "caption": caption})

    for capture in captures:
        caption = (
            f"{capture.get('track_code') or 'track'} "
            f"q={float(capture.get('quality_score') or 0.0):.2f} "
            f"frame={capture.get('frame_index')}"
        )
        add(capture.get("aligned_path") or capture.get("crop_path"), caption)

    for event in events:
        caption = f"{event.get('event_type')} sim={event.get('similarity') or '-'}"
        add(event.get("image_path"), caption)

    for vector in vectors:
        caption = f"{vector.get('source') or 'VECTOR'} q={vector.get('quality_score') or '-'}"
        add(vector.get("image_path"), caption)

    return images


def enroll_uploaded_images(settings, person: dict, uploads) -> dict[str, int]:
    backend = InsightFaceBackend(settings)
    direct = OnnxFaceRecognizer(Path(settings.model_pack_dir) / "glintr100.onnx", use_gpu=settings.use_gpu)
    recognizer = FaceRecognizer(backend, direct)
    quality = FaceQualityScorer(settings.min_face_size)
    qdrant = QdrantStore(settings)
    enrolled = 0
    skipped = 0
    for upload in uploads:
        data = np.frombuffer(upload.getvalue(), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            skipped += 1
            continue
        detections = backend.detect(image)
        if not detections:
            skipped += 1
            continue
        detection = max(detections, key=lambda det: det.det_score * max(det.width, 1.0) * max(det.height, 1.0))
        q = quality.score(image, detection.bbox, detection.landmarks_5, detection.det_score)
        aligned = norm_crop(image, detection.landmarks_5, detection.bbox, image_size=112)
        embedding = recognizer.embed_aligned(aligned)
        if embedding is None:
            embedding = detection.embedding
        if embedding is None:
            skipped += 1
            continue
        gallery_path = _save_gallery_face(settings, person, upload.name, aligned)
        qdrant.upsert_embedding(
            embedding,
            payload={
                "person_id": person["id"],
                "person_code": person["display_code"],
                "person_name": person.get("name"),
                "person_type": person["person_type"],
                "capture_id": None,
                "track_id": None,
                "camera_id": "GALLERY",
                "quality_score": q.quality_score,
                "source": "GALLERY",
                "image_path": str(gallery_path) if gallery_path else getattr(upload, "name", None),
                "created_at": utc_iso(),
            },
        )
        enrolled += 1
    return {"enrolled": enrolled, "skipped": skipped}


def _save_gallery_face(settings, person: dict, upload_name: str, aligned: np.ndarray) -> Path | None:
    safe_name = "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in Path(upload_name).name)
    if not safe_name:
        safe_name = "face.jpg"
    path = Path("data/gallery") / person["display_code"] / f"{int(time.time() * 1000)}_{safe_name}"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if cv2.imwrite(str(path), aligned):
            return path
    except Exception:
        return None
    return None


def _parse_roi_text(text: str) -> list[list[int]]:
    points: list[list[int]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.replace(";", ",").split(",")]
        if len(parts) != 2:
            continue
        points.append([int(float(parts[0])), int(float(parts[1]))])
    return points


def _parse_source(value: str) -> int | str:
    value = value.strip()
    return int(value) if value.isdigit() else value


if __name__ == "__main__":
    main()
