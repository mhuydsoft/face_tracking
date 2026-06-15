# Face CCTV POC

Python POC for CCTV face detection, multi-face tracking, quality-ranked crop selection, track-level face recognition, unknown auto-enrollment, and event logging.

The project uses the local antelopev2 ONNX models only. It does not download model files.

## Architecture

```text
FrameSource
  -> VideoFileSource or RealtimeCameraSource
  -> InsightFace SCRFD detection
  -> IoU + center-distance tracker
  -> FaceQualityScorer
  -> Top-K crops per track
  -> ArcFace 112x112 alignment
  -> glintr100 embedding
  -> Qdrant vector search
  -> track-level identity decision
  -> unknown auto-enrollment
  -> PostgreSQL tracks/captures/events
  -> annotated video or realtime OpenCV display
```

Recognition is deliberately track-level. Active tracks show `checking...` until there are enough good crops and a stable match. If the system is uncertain, it keeps the person unknown instead of assigning a weak identity.

## Folder Structure

```text
app/                  Python package
app/api/              FastAPI routes
app/models/           InsightFace, ONNX, quality, pose adapters
app/pipeline/         video/realtime processing runners
app/storage/          PostgreSQL, Qdrant, file storage
app/tracking/         IoU tracker
app/utils/            alignment, drawing, logging helpers
data/videos/          input videos
data/gallery/         optional known-person enrollment folders
outputs/              crops, aligned faces, videos, logs
models/               local ONNX model files
insightface/models/   InsightFace model-pack path linked to models/
tests/                focused unit tests
```

## Local Install

```bash
cp .env.example .env
pip install -r requirements.txt
```

For CUDA/GPU experimentation outside Docker, install the optional GPU runtime:

```bash
pip install -r requirements-gpu.txt
```

The expected local model layout is already prepared:

```text
insightface/models/antelopev2/1k3d68.onnx
insightface/models/antelopev2/2d106det.onnx
insightface/models/antelopev2/genderage.onnx
insightface/models/antelopev2/glintr100.onnx
insightface/models/antelopev2/scrfd_10g_bnkps.onnx
```

## Start PostgreSQL and Qdrant

```bash
docker compose up -d postgres qdrant
```

The CLI can still run if PostgreSQL or Qdrant is temporarily unavailable. Metadata writes become no-ops and vectors fall back to process-local memory, which is useful for quick smoke tests but not persistent.

This compose file publishes this project's Qdrant on host port `6335` to avoid common conflicts with an existing Qdrant on `6333`. Inside Docker, the app still connects to `http://qdrant:6333`.

## Inspect Models

```bash
python -m app.cli inspect-models
```

This prints ONNX input and output names, shapes, and providers for every model in the local pack.

## Video Mode

```bash
python -m app.cli video \
  --input data/videos/test.mp4 \
  --camera-id CAM_01 \
  --camera-name "Gate Camera 01" \
  --site-name "Demo Site" \
  --output outputs/annotated_videos/test_annotated.mp4 \
  --display \
  --preset balanced
```

Outputs:

- annotated MP4 under `outputs/annotated_videos/`
- raw face crops under `outputs/crops/`
- aligned 112x112 faces under `outputs/aligned/`
- tracks, captures, persons, and events in PostgreSQL when available
- embeddings in Qdrant when available

## Realtime Webcam

```bash
python -m app.cli realtime \
  --source 0 \
  --camera-id CAM_WEBCAM \
  --camera-name "Webcam Demo" \
  --preset fast \
  --display
```

Press `q` to quit.

## Realtime RTSP

```bash
python -m app.cli realtime \
  --source "rtsp://username:password@ip:554/stream1" \
  --camera-id CAM_RTSP_01 \
  --camera-name "Gate RTSP Camera 01" \
  --preset fast \
  --display
```

Realtime capture uses a latest-frame strategy. If processing falls behind, old frames are dropped instead of increasing latency.

## FastAPI

```bash
uvicorn app.api.main:app --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /health`
- `GET /persons`
- `GET /persons?person_type=UNKNOWN`
- `PATCH /persons/{person_id}`
- `GET /events`
- `GET /tracks/{track_id}`
- `POST /search/face`
- `POST /process/video`

The `/process/video` endpoint is synchronous for the POC.

## Streamlit UI

Run locally:

```bash
streamlit run app/ui/streamlit_app.py
```

Run with Docker Compose:

```bash
docker compose up -d streamlit
```

Open:

```text
http://localhost:8501
```

The UI supports video upload processing and realtime preview from a server-side webcam index such as `0` or an RTSP URL.

## Gallery Enrollment

Folder format:

```text
data/gallery/
  Nguyen_Van_A/
    1.jpg
    2.jpg
  Tran_Van_B/
    1.jpg
```

Run:

```bash
python -m app.cli enroll --gallery data/gallery
```

Each folder creates a `KNOWN` person and stores good image embeddings in Qdrant with source `GALLERY`.

## Unknown Auto-Enrollment

When a track has enough high-quality crops and does not match an existing vector, the pipeline creates `UNKNOWN_000001`, `UNKNOWN_000002`, and so on. The mean track embedding is stored in Qdrant. Later appearances can match the existing unknown if similarity is high enough.

Unknowns can be renamed with:

```http
PATCH /persons/{person_id}
{
  "name": "Nguyen Van A",
  "person_type": "KNOWN",
  "group_type": "STAFF"
}
```

Future detections show the renamed person because Qdrant payloads keep the person id and the API/database holds the updated name. For best display consistency after rename, re-enroll a few gallery images for that person.

## Presets

```text
fast:
  PROCESS_FPS=4
  DET_SIZE=480
  RECOGNITION_INTERVAL_FRAMES=8
  MIN_GOOD_CROPS_TO_RECOGNIZE=2

balanced:
  PROCESS_FPS=8
  DET_SIZE=640
  RECOGNITION_INTERVAL_FRAMES=5
  MIN_GOOD_CROPS_TO_RECOGNIZE=3

accurate:
  PROCESS_FPS=12
  DET_SIZE=800
  RECOGNITION_INTERVAL_FRAMES=3
  MIN_GOOD_CROPS_TO_RECOGNIZE=5
```

Default preset is `balanced`.

## Threshold Tuning

Main knobs are in `.env`:

- `DETECTION_THRESHOLD`
- `MIN_QUALITY_SCORE`
- `MIN_FACE_SIZE`
- `MIN_POSE_SCORE`
- `MIN_LANDMARK_SCORE`
- `MIN_SHARPNESS_SCORE`
- `MIN_BRIGHTNESS_SCORE`
- `MAX_FACES_PER_FRAME`
- `SAVE_LOW_QUALITY_CROPS`
- `AUTO_ENROLL_MIN_QUALITY`
- `KNOWN_MATCH_THRESHOLD`
- `UNKNOWN_MATCH_THRESHOLD`
- `TOP1_TOP2_MARGIN`
- `STABLE_MATCH_COUNT`
- `TRACK_IOU_THRESHOLD`
- `TRACK_MAX_MISSED_FRAMES`

For security demos, prefer raising match thresholds and accepting more unknown labels instead of increasing false positives.

The pipeline now applies a hard quality gate before tracking and embedding. Faces that are too small, too side-facing, blurry, dark/overexposed, or have bad landmarks are rejected before they can create tracks. Per-frame performance metrics are written as JSONL under `outputs/logs/perf/`.

## GPU Docker Override

If the host has NVIDIA Container Toolkit configured, build/run the GPU variant:

```bash
DOCKER_BUILDKIT=0 docker compose -f docker-compose.yml -f docker-compose.gpu.yml build app streamlit
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d app streamlit
```

This sets `USE_GPU=true` and requests all GPUs. If CUDA is not available to ONNXRuntime, the app logs a warning and falls back to CPU.

## Docker

```bash
cp .env.example .env
docker compose up --build
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

OpenCV GUI display is not expected to work well inside Docker. Run realtime display locally and use Docker for PostgreSQL, Qdrant, and the FastAPI service.

## Tests

```bash
pytest
```

The included tests cover IoU/tracker behavior and quality-score ranges. End-to-end model tests require the Python dependencies and local ONNX model files.

## Known Limitations

- The direct ONNX path is implemented for recognition and model inspection. Detection uses InsightFace's SCRFD wrapper.
- Qdrant payload names are point-in-time metadata. After renaming a person, the database is authoritative, but old vector payload names may still show the original code unless vectors are refreshed.
- The API video processing endpoint runs synchronously.
- The tracker is intentionally simple and does not handle long occlusion or heavy camera motion as well as DeepSORT/ByteTrack.
- PostgreSQL tables auto-create for POC convenience; use Alembic for production migrations.
