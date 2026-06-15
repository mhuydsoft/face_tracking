# Tài Liệu Kỹ Thuật Workflow — Face Tracking System

> Dự án: Face CCTV POC  
> Mục đích: Phát hiện khuôn mặt, multi-face tracking, lựa chọn crop chất lượng cao, nhận dạng khuôn mặt cấp độ track, tự động enroll unknown, ghi log sự kiện.

---

## 1. Tổng Quan Kiến Trúc (High-Level Architecture)

Hệ thống hoạt động theo pipeline xử lý từng frame, với flow chính:

```
FrameSource (Video File / Realtime Camera)
  → SCRFD Detection (InsightFace)
  → ROI Filtering
  → Quality Gate (size, pose, landmark, sharpness, brightness)
  → IoU + Center-Distance Tracker
  → Top-K Crop Selection per Track
  → ArcFace 112×112 Alignment
  → glintr100 Embedding (ONNX or InsightFace)
  → Qdrant Vector Search
  → Track-Level Identity Decision
  → Unknown Auto-Enrollment
  → PostgreSQL (tracks, captures, persons, events)
  → Annotated Video Output / OpenCV Display
```

Hệ thống có hai chế độ xử lý chính:
- **Video Mode** (`VideoRunner`): Xử lý file video offline, xuất video đã annotate.
- **Realtime Mode** (`RealtimeRunner`): Xử lý camera (webcam, RTSP) realtime, hiển thị OpenCV window.

Cả hai mode đều sử dụng chung một pipeline lõi: `FacePipeline.process_frame()`.

---

## 2. Kiến Trúc Module (Module Architecture)

### 2.1 Entry Points

| Module | File | Chức năng |
|--------|------|-----------|
| CLI | `app/cli.py` | argparse-based CLI: `video`, `realtime`, `enroll`, `inspect-models` |
| FastAPI | `app/api/main.py` | REST API server: process video, search face, list persons/events |
| Streamlit UI | `app/ui/streamlit_app.py` | Web UI cho upload video và realtime preview |

### 2.2 Core Pipeline

| Module | File | Chức năng |
|--------|------|-----------|
| `FacePipeline` | `app/pipeline/face_pipeline.py` | Pipeline xử lý chính: detect → filter → track → recognize → persist |
| `VideoRunner` | `app/pipeline/video_runner.py` | Orchestrator cho video file, quản lý stride, writer, tqdm |
| `RealtimeRunner` | `app/pipeline/realtime_runner.py` | Orchestrator cho realtime, dùng latest-frame strategy |
| `VideoFileSource` | `app/pipeline/frame_source.py` | Đọc frame từ video file |
| `RealtimeCameraSource` | `app/pipeline/frame_source.py` | Capture realtime thread-safe với buffer size = 1 |

### 2.3 Tracking

| Module | File | Chức năng |
|--------|------|-----------|
| `Track` | `app/tracking/track.py` | Data class cho một track: captures, embeddings, identity state |
| `BestCapture` | `app/tracking/track.py` | Capture tốt nhất của track (top-K theo quality score) |
| `IouTracker` | `app/tracking/iou_tracker.py` | Tracker dùng IoU + center distance + Hungarian algorithm |
| `iou()` | `app/tracking/iou_tracker.py` | Tính Intersection over Union |
| `normalized_center_distance()` | `app/tracking/iou_tracker.py` | Khoảng cách center chuẩn hóa |

### 2.4 Models (AI Inference)

| Module | File | Chức năng |
|--------|------|-----------|
| `InsightFaceBackend` | `app/models/insightface_backend.py` | Wrapper InsightFace: load model pack, detect faces |
| `FaceDetection` | `app/models/face_detector.py` | Data class cho một detection: bbox, landmarks, embedding |
| `FaceQualityScorer` | `app/models/face_quality.py` | Tính quality score composite từ nhiều metrics |
| `QualityResult` | `app/models/face_quality.py` | Data class chứa các sub-scores |
| `FaceRecognizer` | `app/models/face_recognizer.py` | Dual-path recognizer (InsightFace + ONNX) |
| `OnnxFaceRecognizer` | `app/models/face_recognizer.py` | ONNX Runtime inference cho glintr100 |
| `PoseEstimator` | `app/models/pose_estimator.py` | Estimate frontal face score từ 5 landmarks |

### 2.5 Storage

| Module | File | Chức năng |
|--------|------|-----------|
| `Repository` | `app/storage/repository.py` | CRUD PostgreSQL qua SQLAlchemy (tracks, captures, persons, events) |
| `QdrantStore` | `app/storage/qdrant_store.py` | Vector search (Qdrant hoặc in-memory fallback) |
| `FileStore` | `app/storage/file_store.py` | Lưu crop và aligned images xuống disk |
| `Database` | `app/storage/db.py` | Session management cho SQLAlchemy |

### 2.6 Utils

| Module | File | Chức năng |
|--------|------|-----------|
| `Alignment` | `app/utils/alignment.py` | ArcFace alignment (similarity transform), L2 normalize, mean embedding |
| `Drawing` | `app/utils/drawing.py` | Vẽ bbox, label, FPS, latency lên frame |
| `ROI` | `app/utils/roi.py` | Load/save camera ROI polygon từ JSON, kiểm tra bbox inside ROI |
| `PerfLogger` | `app/utils/perf_logger.py` | Ghi metrics từng frame ra JSONL |
| `Image Utils` | `app/utils/image_utils.py` | Crop bbox, safe imwrite |

### 2.7 API Routes

| Module | File | Endpoints |
|--------|------|-----------|
| `routes_process.py` | `app/api/routes_process.py` | `POST /process/video` |
| `routes_search.py` | `app/api/routes_search.py` | `POST /search/face` |
| `routes_persons.py` | `app/api/routes_persons.py` | `GET /persons`, `PATCH /persons/{id}` |
| `routes_events.py` | `app/api/routes_events.py` | `GET /events`, `GET /tracks/{id}` |

---

## 3. Luồng Xử Lý Chi Tiết (Detailed Processing Flow)

### 3.1 Video Mode (`VideoRunner.run()`)

```
Input: video file path
  → Mở VideoFileSource (cv2.VideoCapture)
  → Tạo cv2.VideoWriter cho annotated output
  → Tạo FacePipeline (lazy loading models)
  → Tính stride = max(frame_skip, round(source_fps / process_fps))
  → Vòng lặp for each frame:
      1. Nếu frame_index % stride == 0:
          → FacePipeline.process_frame() → full pipeline
      2. Nếu không:
          → FacePipeline.annotate_frame() → chỉ vẽ annotation dùng tracks hiện tại
      3. writer.write(annotated_frame)
      4. Nếu display: cv2.imshow()
  → Kết thúc: pipeline.close() (finalize all tracks) → writer.release() → source.release()
```

**Stride mechanism**: Giảm tải xử lý bằng cách chỉ process frame theo tỉ lệ `process_fps`. Các frame skip vẫn được annotate với trạng thái track hiện tại, đảm bảo output video mượt.

### 3.2 Realtime Mode (`RealtimeRunner.run()`)

```
Input: camera index (int) hoặc RTSP URL (str)
  → Mở RealtimeCameraSource (thread riêng, buffer size = 1)
  → Tạo FacePipeline
  → Vòng lặp:
      1. frame_source.read_latest() → lấy frame mới nhất (thread-safe copy)
      2. Nếu frame_index đã xử lý → sleep(5ms) và skip
      3. Rate limiting: min_interval = 1.0 / process_fps
          → Nếu chưa đủ interval: chỉ annotate + display, không process
          → Nếu đủ interval: process_frame() + display
      4. Nếu 'q' pressed → break
  → Kết thúc: pipeline.close() → frame_source.stop() → destroy windows
```

**Latest-frame strategy**: Không dùng queue, chỉ giữ frame mới nhất. Nếu processing chậm hơn capture, frame cũ bị drop tự động.

### 3.3 FacePipeline.process_frame() — Pipeline Lõi

```python
def process_frame(frame, frame_index, timestamp):
    1. Ghi nhận start time (perf_counter)
    2. InsightFaceBackend.detect(frame) → list[FaceDetection]
        └─ Chạy SCRFD detection model
        └─ Output: bbox (x1,y1,x2,y2), det_score, landmarks_5 (optional), embedding (optional)
    
    3. _filter_detections(frame, detections) → (accepted, rejected)
        └─ for each detection:
            a. Kiểm tra ROI: nếu bbox center không nằm trong polygon → reject "outside_roi"
            b. FaceQualityScorer.score() → tính composite quality score
            c. _passes_quality_gate() → kiểm tra từng threshold:
                - min_face_size → "too_small"
                - min_quality_score → "low_quality"
                - min_pose_score → "low_pose"
                - min_landmark_score → "bad_landmark"
                - min_sharpness_score → "low_sharpness"
                - min_brightness_score → "bad_brightness"
            d. Nếu pass → accepted; nếu không → rejected (ghi reject_reason)
        └─ Sort accepted theo quality_score giảm dần
        └─ Giới hạn max_faces_per_frame: overflow → rejected "max_faces_per_frame"
    
    4. tracker.update(accepted, frame_index, timestamp) → TrackerUpdate
        └─ (Chi tiết ở phần Tracker Algorithm)
    
    5. for each track in update.created:
        └─ _register_track(track) → INSERT vào PostgreSQL tracks table + event "APPEAR"
    
    6. for each (track, detection) in update.matched:
        └─ _handle_visible_track(frame, frame_index, timestamp, track, detection)
            (Chi tiết ở phần Handle Visible Track)
    
    7. for each track in update.finalized:
        └─ finalize_track(track, video_path)
            (Chi tiết ở phần Finalize Track)
    
    8. Tính latency, FPS, annotate frame với draw_tracks()
    9. Ghi perf metrics ra JSONL
    10. Return PipelineResult
```

### 3.4 _handle_visible_track() — Xử Lý Track Đang Active

```python
def _handle_visible_track(frame, frame_index, timestamp, track, detection):
    1. Nếu track chưa có db_id → _register_track()
    
    2. Tính quality score (nếu chưa có từ bước filter)
    
    3. Crop raw face từ bbox → crop_bbox()
    
    4. ArcFace alignment: norm_crop() với 5 landmarks
        └─ estimateAffinePartial2D(landmarks, ARCFACE_DST)
        └─ warpAffine → aligned 112×112
    
    5. Nếu pass quality gate:
        └─ recognizer.embed_aligned(aligned) → embedding vector (512-d)
        └─ Ưu tiên InsightFace recognition model
        └─ Fallback: ONNX glintr100 → l2_normalize
    
    6. Lưu crop + aligned images xuống disk (nếu save_low_quality_crops hoặc pass gate)
    
    7. INSERT face_capture vào PostgreSQL (bbox, quality sub-scores, paths)
    
    8. track.add_capture(BestCapture, top_k=settings.top_k_crops_per_track)
        └─ Append capture, sort by quality_score descending
        └─ Giữ top-K captures tốt nhất
    
    9. Nếu đến interval recognition:
        └─ frame_index - last_recognition_frame >= recognition_interval_frames
        └─ AND identity_state == "CHECKING"
        └─ → _recognize_track(track, final=False)
```

### 3.5 _recognize_track() — Nhận Dạng Cấp Độ Track

```python
def _recognize_track(track, final):
    1. Lấy good_embeddings(min_quality_score):
        └─ Chỉ lấy captures có quality_score >= min_quality_score
        └─ Bỏ qua captures không có embedding
    
    2. Nếu số embeddings < min_good_crops_to_recognize → return (chưa đủ)
    
    3. mean_embedding(embeddings) → track_embedding
        └─ np.mean(stacked_embeddings) → L2 normalize
    
    4. qdrant.search(track_embedding, top_k=5):
        └─ Cosine similarity search trên Qdrant collection (hoặc in-memory)
        └─ Trả về List[VectorSearchResult] (person_id, similarity, payload)
    
    5. _accepted_match(track, results, final) → candidate | None
        (Chi tiết ở phần Match Decision)
    
    6. Nếu accepted:
        └─ _assign_match(track, accepted, track_embedding)
            - _resolve_match_person() → đồng bộ Qdrant payload với PostgreSQL person
            - track.set_identity(person_id, label, similarity, state)
            - Tạo event "MATCH" (chỉ 1 lần)
            - _upsert_track_embedding() → upsert mean embedding vào Qdrant (source="CCTV_CROP")
    
    7. Nếu không accepted và auto_enroll_unknown và mean_quality >= auto_enroll_min_quality:
        └─ _auto_enroll_unknown(track, track_embedding)
            - repository.next_person_code("UNKNOWN") → "UNKNOWN_000001"
            - repository.create_person()
            - track.set_identity()
            - qdrant.upsert_embedding() (source="AUTO_ENROLL")
            - Tạo event "UNKNOWN_CREATED"
```

### 3.6 Match Decision Algorithm

```python
def _accepted_match(track, results, final):
    1. Nếu không có results → None
    
    2. Lấy top1
    3. Tìm top_known đầu tiên có person_type != UNKNOWN
    
    4. Nếu tồn tại top_known AND similarity >= known_match_threshold:
        └─ candidate = top_known (ưu tiên KNOWN hơn UNKNOWN)
    5. Ngược lại: candidate = top1
    
    6. Xác định threshold:
        └─ Nếu candidate là KNOWN → known_match_threshold
        └─ Nếu candidate là UNKNOWN → unknown_match_threshold
    
    7. Nếu candidate.similarity < threshold → None (chưa đủ tự tin)
    
    8. Tìm top2 khác person_id với candidate:
        └─ Nếu tồn tại AND (top1.similarity - top2.similarity) < top1_top2_margin → None (không đủ margin)
    
    9. Stable match check:
        └─ Nếu final=True hoặc candidate là KNOWN → accept ngay
        └─ Nếu candidate là UNKNOWN:
            - track.update_candidate_history(candidate_id, stable_match_count)
            - Chỉ accept khi count >= stable_match_count (cần nhiều frame match liên tiếp)
    
    10. Return candidate hoặc None
```

**Logic chính**: Ưu tiên match KNOWN hơn UNKNOWN. Đòi hỏi similarity threshold cao hơn cho UNKNOWN (0.60) so với KNOWN (0.55). Yêu cầu stable match cho UNKNOWN.

### 3.7 Finalize Track

```python
def finalize_track(track, video_path):
    1. Nếu identity_state == "CHECKING":
        └─ Nếu đủ good embeddings → force _recognize_track(final=True)
        └─ Nếu không đủ → set identity "LOW_QUALITY"
            └─ Tạo event "LOW_QUALITY"
    
    2. Nếu có best_captures → lấy capture_id tốt nhất
    
    3. repository.update_track_final():
        └─ UPDATE tracks SET end_time, frame_end, final_person_id, final_label,
           final_similarity, status, best_capture_id
```

---

## 4. Thuật Toán Tracker (Tracker Algorithm)

### 4.1 IouTracker

```
Input: list[FaceDetection], frame_index, timestamp

1. Nếu chưa có active track → tạo track mới cho mỗi detection
   Ngược lại:
   
2. Xây dựng cost matrix (n_tracks × n_detections):
    cost = 0.7 * (1.0 - iou(track.bbox, det.bbox))
          + 0.3 * normalized_center_distance(track.bbox, det.bbox)
    
3. Hungarian assignment (scipy.optimize.linear_sum_assignment)
   Fallback: greedy assignment nếu scipy không available

4. Filter matches:
   - iou < threshold AND center_distance > 0.45 → reject match
   - cost > 0.85 → reject match

5. Kết quả:
   - matched: (track, detection) pairs
   - unmatched_tracks: tracks không match được → mark_missed()
   - unmatched_dets: detections không match → _new_track()

6. Finalize tracks có missed_frames > max_missed_frames

7. Output TrackerUpdate { matched, created, finalized, active }
```

### 4.2 Track State Machine

```
Trạng thái của Track:

CREATED (start_frame)
  ↓
CHECKING (identity chưa xác định)
  ├── Đủ good embeddings + match thành công → KNOWN hoặc UNKNOWN
  ├── Đủ good embeddings + auto_enroll → UNKNOWN
  └── Finalize khi không đủ quality → LOW_QUALITY
  ↓
KNOWN / UNKNOWN / LOW_QUALITY (confirmed_person_id được set)
  ↓
FINALIZED (kết thúc track, thông tin được lưu vào DB)
```

### 4.3 Top-K Capture Selection

- Mỗi track giữ top-K captures tốt nhất theo `quality_score`
- Khi có capture mới: `append → sort → del best_captures[top_k:]`
- `good_embeddings()` chỉ lấy captures có quality >= `min_quality_score`
- `mean_quality = np.mean([c.quality_score for c in best_captures])`

---

## 5. Chất Lượng Khuôn Mặt (Face Quality Scoring)

### 5.1 Composite Quality Score

```
Quality = 0.30 * SizeScore
        + 0.25 * PoseScore
        + 0.20 * SharpnessScore
        + 0.10 * BrightnessScore
        + 0.10 * DetectionScore
        + 0.05 * LandmarkScore
```

### 5.2 Sub-Scores Chi Tiết

| Sub-Score | Phương Pháp | Range |
|-----------|-------------|-------|
| **SizeScore** | Linear piecewise dựa trên min(height, width) | 0.0 – 1.0 |
| `< 40px` → 0.0, `40-80px` → 0.0-0.7, `80-100px` → 0.7-1.0, `>100px` → 1.0 | |
| **PoseScore** | 5-landmark heuristic (roll, nose offset, mouth offset, eye ratio) | 0.0 – 1.0 |
| **SharpnessScore** | Laplacian variance / 250.0 | 0.0 – 1.0 |
| **BrightnessScore** | Mean pixel intensity (80-180 ideal) | 0.0 – 1.0 |
| **DetectionScore** | Trực tiếp từ det_score | 0.0 – 1.0 |
| **LandmarkScore** | Inside ratio, eye/mouth distance, vertical order | 0.0 – 1.0 |

### 5.3 Quality Gate (Hard Thresholds)

Tất cả thresholds được config qua `.env`:

| Threshold | Default | Mục đích |
|-----------|---------|----------|
| `min_face_size` | 50px | Loại face quá nhỏ |
| `min_quality_score` | 0.55 | Composite quality |
| `min_pose_score` | 0.55 | Góc nghiêng quá lớn |
| `min_landmark_score` | 0.60 | Landmark không chính xác |
| `min_sharpness_score` | 0.20 | Ảnh bị mờ/blur |
| `min_brightness_score` | 0.30 | Quá tối hoặc quá sáng |

Nếu bất kỳ threshold nào không đạt, face bị reject và không vào tracker.

---

## 6. Luồng Lưu Trữ (Storage Flow)

### 6.1 Phân Biệt PostgreSQL vs Qdrant

| Tiêu chí | PostgreSQL | Qdrant |
|-----------|------------|--------|
| **Mục đích** | Lưu dữ liệu có cấu trúc (metadata, quan hệ, lịch sử) | Lưu vector embeddings + payload để similarity search |
| **Dữ liệu chính** | persons, cameras, tracks, face_captures, face_events | 512-D face embeddings + payload (person_id, source, ...) |
| **Kiểu truy vấn** | SQL: SELECT, JOIN, filter theo thời gian/loại/ID | Cosine similarity search: "tìm face giống nhất" |
| **Quan hệ** | Có foreign keys (truck → camera, capture → track, ...) | Phi quan hệ, chỉ lưu payload kèm vector |
| **Số collection/table** | **5 tables** (persons, cameras, tracks, face_captures, face_events) | **1 collection** (`face_embeddings`) |
| **Fallback khi offline** | In-memory fallback (IDs tự sinh, log ra console) | In-memory dict cho vector search |
| **Vai trò trong pipeline** | Lưu kết quả nhận dạng, track history, events để query sau | Lưu embeddings để search/match face, enroll gallery |

**Tóm tắt**: PostgreSQL lưu **ai, khi nào, ở đâu** (structured metadata). Qdrant lưu **face này giống ai** (vector similarity). Cả hai đều có fallback in-memory.

### 6.2 PostgreSQL — 5 Tables Chi Tiết

```sql
-- 1. persons: Thông tin nhân sự (KNOWN / UNKNOWN)
--    Lưu: mã hiển thị, tên, loại (KNOWN/UNKNOWN), nhóm (STAFF/UNKNOWN), trạng thái
persons:    id (PK), display_code (UNIQUE), name, person_type, group_type, 
            status, created_at, updated_at

-- 2. cameras: Thông tin camera
--    Lưu: mã camera, tên, site, vị trí, hướng, source URL
cameras:    id (PK), camera_code (UNIQUE), name, site_name, location, 
            direction, source_url, created_at, updated_at

-- 3. tracks: Mỗi track là một lần xuất hiện của một khuôn mặt
--    Lưu: thời gian bắt đầu/kết thúc, frame range, kết quả nhận dạng cuối cùng
tracks:     id (PK), track_code, camera_id (FK→cameras), source_type, source_name,
            start_time, end_time, frame_start, frame_end,
            final_person_id (FK→persons), final_label, final_similarity,
            status, best_capture_id, created_at, updated_at

-- 4. face_captures: Mỗi capture là một frame capture của một track
--    Lưu: quality scores đầy đủ (6 sub-scores), bbox, đường dẫn file ảnh
face_captures: id (PK), track_id (FK→tracks), camera_id (FK→cameras), 
               person_id (FK→persons), timestamp, frame_index,
               bbox_x1, bbox_y1, bbox_x2, bbox_y2,
               det_score, quality_score, sharpness_score, brightness_score,
               size_score, pose_score, landmark_score,
               crop_path, aligned_path, embedding_id, created_at

-- 5. face_events: Log tất cả sự kiện quan trọng
--    Lưu: loại event (APPEAR/MATCH/UNKNOWN_CREATED/LOW_QUALITY), 
--          thông tin kèm theo, đường dẫn ảnh/video
face_events: id (PK), event_type, camera_id (FK→cameras), track_id (FK→tracks),
             person_id (FK→persons), timestamp, frame_index,
             label, similarity, image_path, video_path, message, created_at
```

**Tổng cộng: 5 tables** — mỗi table có `id (UUID PK)` + `created_at`/`updated_at` timestamps.

### 6.3 Qdrant — 1 Collection

- **Collection**: `face_embeddings` (Cosine distance, 512-dimensional vectors)
- **Payload chứa**: person_id, person_code, person_name, person_type, capture_id, track_id, camera_id, quality_score, source, image_path, created_at
- **Sources**: `GALLERY` (enroll ảnh từ thư mục), `CCTV_CROP` (track match thành công), `AUTO_ENROLL` (unknown tự động)

### 6.4 File Store

```
outputs/
├── crops/         Raw face crops (jpg)
│   └── Track_001/
│       ├── Track_001_frame_00000001_q_0.85.jpg
│       └── ...
├── aligned/       Aligned 112×112 faces (jpg)
│   └── Track_001/ ... 
├── annotated_videos/  Output MP4
│   └── test_annotated.mp4
├── logs/
│   └── perf/      JSONL per-frame metrics
└── snapshots/
```

### 6.5 Graceful Degradation

Hệ thống vẫn hoạt động khi PostgreSQL hoặc Qdrant không available:
- PostgreSQL: dùng in-memory fallback cho IDs, log events ra console
- Qdrant: dùng in-memory dict cho vector search
- File store: luôn available (filesystem)
- Models: chỉ fallback nếu GPU không available → CPU

---

## 7. Gallery Enrollment Flow

```
CLI: python -m app.cli enroll --gallery data/gallery
  → Duyệt từng thư mục con (mỗi thư mục = 1 person)
  → next_person_code("PERSON") → "PERSON_000001"
  → create_person(type="KNOWN", group="STAFF")
  → for each image:
      1. InsightFaceBackend.detect()
      2. Chọn detection tốt nhất (max det_score * width * height)
      3. FaceQualityScorer.score()
      4. Nếu quality < min_quality_score → skip
      5. norm_crop() → ArcFace alignment
      6. embed_aligned() → embedding
      7. qdrant.upsert_embedding() (source="GALLERY")
  → Output: số embeddings đã enroll
```

---

## 8. REST API Endpoints

| Method | Path | Chức năng | Parameters |
|--------|------|-----------|------------|
| GET | `/health` | Health check | - |
| GET | `/persons` | List persons | `person_type`, `limit` |
| PATCH | `/persons/{id}` | Update person | body: name, person_type, group_type |
| GET | `/events` | List events | `camera_id`, `person_id`, `start_time`, `end_time`, `limit` |
| GET | `/tracks/{id}` | Track detail với captures + events | - |
| POST | `/search/face` | Search face by image | Upload file, threshold |
| POST | `/process/video` | Process video file async | body: video_path, camera_id, preset |

---

## 9. Presets & Performance Config

| Preset | Process FPS | Det Size | Recognition Interval | Min Crops | Max Faces/Frame |
|--------|-------------|----------|---------------------|-----------|-----------------|
| `fast` | 4 | 480 | 8 frames | 2 | 3 |
| `balanced` | 8 | 640 | 5 frames | 3 | 5 |
| `accurate` | 12 | 800 | 3 frames | 5 | 10 |

---

## 10. Thresholds for Security Demos

Tham số quan trọng trong `.env`:

| Parameter | Default | Ghi chú |
|-----------|---------|---------|
| `KNOWN_MATCH_THRESHOLD` | 0.55 | Threshold cho match KNOWN person |
| `UNKNOWN_MATCH_THRESHOLD` | 0.60 | Cao hơn, tránh false positive unknown |
| `TOP1_TOP2_MARGIN` | 0.08 | Minimum gap giữa top1 và top2 |
| `STABLE_MATCH_COUNT` | 3 | Số frame liên tiếp match cùng ID |
| `AUTO_ENROLL_MIN_QUALITY` | 0.65 | Chỉ auto-enroll track chất lượng cao |

---

## 11. Event Types

| Event Type | Ý nghĩa | Ghi chú |
|------------|---------|---------|
| `APPEAR` | Track mới xuất hiện | Khi track được tạo |
| `MATCH` | Track match với person (KNOWN/UNKNOWN) | Chỉ 1 lần/track |
| `UNKNOWN_CREATED` | Auto-enroll unknown person | Khi không match nhưng đủ quality |
| `LOW_QUALITY` | Track kết thúc không đủ quality | Không thể nhận dạng |

---

## 12. Data Flow Diagram

```
                    ┌─────────────────────────────────────────────┐
                    │              Frame Source                   │
                    │  (VideoFileSource / RealtimeCameraSource)   │
                    └───────────────────┬─────────────────────────┘
                                        │ frame + frame_index
                                        ▼
                    ┌─────────────────────────────────────────────┐
                    │         InsightFaceBackend.detect()         │
                    │         (SCRFD ONNX Model)                  │
                    └───────────────────┬─────────────────────────┘
                                        │ List[FaceDetection]
                                        ▼
                    ┌─────────────────────────────────────────────┐
                    │            _filter_detections()             │
                    │  ┌─────────┐      ┌──────────────────┐     │
                    │  │ ROI     │─────▶│ Quality Scoring   │     │
                    │  │ Check   │      │ + Gate Thresholds │     │
                    │  └─────────┘      └────────┬───────────┘     │
                    │                   accepted │ rejected         │
                    └─────────────────────────────┼─────────────────┘
                                                  │ accepted faces
                                                  ▼
                    ┌─────────────────────────────────────────────┐
                    │          IouTracker.update()               │
                    │  ┌──────────┐   ┌───────────────────┐      │
                    │  │ Hungarian│   │ IoU + Center Dist │      │
                    │  │ Matching │   │ Cost Matrix       │      │
                    │  └────┬─────┘   └───────────────────┘      │
                    │       │                                     │
                    │  ┌────┴─────┬─────────────┬──────────┐     │
                    │  │  Matched │ Unmatched   │ Unmatched│     │
                    │  │  Tracks  │ Tracks      │ Dets    │     │
                    │  │  ─────── │ (miss++)    │ (create) │     │
                    │  │  update  │ finalize if │ new      │     │
                    │  │  detect  │ > max_miss  │ tracks   │     │
                    │  └──────────┴─────────────┴──────────┘     │
                    └───────────────────┬─────────────────────────┘
                                        ▼
           ┌─────────────────────────────────────────────────────────┐
           │              _handle_visible_track()                    │
           │  ┌──────────┐  ┌──────────┐  ┌──────────────────────┐  │
           │  │ Crop &   │  │ Embed    │  │ Save to FileStore +  │  │
           │  │ Align    │  │ (ArcFace │  │ PostgreSQL Capture   │  │
           │  │ (112×112)│  │ → ONNX) │  │ + Top-K Selection    │  │
           │  └──────────┘  └────┬─────┘  └──────────────────────┘  │
           │                     │                                   │
           │                     ▼                                   │
           │  ┌────────────────────────────────────────────────────┐ │
           │  │  Periodic Recognition (every N frames)            │ │
           │  │  ┌──────────┐  ┌──────────┐  ┌────────────────┐  │ │
           │  │  │ Mean     │  │ Qdrant   │  │ Match Decision │  │ │
           │  │  │ Embedding│─▶│ Search   │─▶│ (thresholds +  │  │ │
           │  │  │ (top-K)  │  │ (top-5)  │  │ stable check)  │  │ │
           │  │  └──────────┘  └────┬─────┘  └────────┬───────┘  │ │
           │  │                     │                   │          │ │
           │  │              ┌──────┴──────┐    ┌──────┴──────┐   │ │
           │  │              │ Matched     │    │ No Match +  │   │ │
           │  │              │ Assign ID   │    │ Auto Enroll │   │ │
           │  │              │ + Upsert    │    │ → UNKNOWN   │   │ │
           │  │              │ Embedding   │    │ Person       │   │ │
           │  │              └─────────────┘    └─────────────┘   │ │
           │  └────────────────────────────────────────────────────┘ │
           └─────────────────────────────────────────────────────────┘
                                        ▼
                    ┌─────────────────────────────────────────────┐
                    │            finalize_track()                 │
                    │  ├─ Force final recognition nếu CHECKING    │
                    │  ├─ Update track status in PostgreSQL       │
                    │  └─ Log LOW_QUALITY nếu không đủ crops     │
                    └─────────────────────────────────────────────┘
                                        ▼
                    ┌─────────────────────────────────────────────┐
                    │              Annotate Frame                 │
                    │  (draw bbox, label, similarity, quality)    │
                    └─────────────────────────────────────────────┘
                                        ▼
                    ┌─────────────────────────────────────────────┐
                    │           Write Perf Metrics JSONL          │
                    └─────────────────────────────────────────────┘
```

---

## 13. Processing Mode Comparison

| Aspect | Video Mode | Realtime Mode |
|--------|------------|---------------|
| Frame source | File (cv2.VideoCapture) | Camera/RTSP (thread) |
| Processing | Stride-based skip | Rate-limited (min_interval) |
| Display | Optional OpenCV | Primary mode |
| Output | Annotated MP4 | Live window |
| Frame strategy | Sequential (mượt) | Latest-frame (low latency) |
| End condition | File end hoặc 'q' | 'q' hoặc interrupt |

---

## 14. Model Pipeline Detail

### Detection Path

```
Frame (BGR) 
  → InsightFaceApp.get(frame)
    → SCRFD_10g ONNX model
    → Output: bbox[4], det_score, kps[5×2], embedding[512] (optional)
  → Filter by detection_threshold
  → Wrap in FaceDetection dataclass
```

### Recognition Path (Dual)

```
Path 1: InsightFaceBackend.recognition_model.get_feat(aligned)
  └─ Ưu tiên nếu model loaded
Path 2: OnnxFaceRecognizer.embed(aligned)
  └─ ONNX glintr100:
      1. resize(112×112)
      2. blobFromImage(1/127.5, mean=127.5)
      3. session.run() → raw embedding
      4. l2_normalize()
  └─ Fallback khi InsightFace model không available
```

### Quality Scoring Path

```
Crop (bbox) + Landmarks (5pt) + det_score
  → SizeScore: piecewise linear based on face side
  → PoseScore: roll + nose offset + mouth offset + eye ratio
  → SharpnessScore: Laplacian variance
  → BrightnessScore: mean pixel intensity
  → DetectionScore: clip(det_score, 0, 1)
  → LandmarkScore: inside ratio + eye/mouth geometry + vertical order
  → Weighted sum → composite quality_score
```

---

## 15. Code Directory Reference

```
app/
├── cli.py                    # CLI entry point (argparse)
├── config.py                 # Settings class, PRESETS, env loading
│
├── pipeline/
│   ├── face_pipeline.py      # Core pipeline: FrameProcessor
│   ├── frame_source.py       # VideoFileSource, RealtimeCameraSource
│   ├── video_runner.py       # Video orchestrator
│   └── realtime_runner.py    # Realtime orchestrator
│
├── models/
│   ├── face_detector.py      # FaceDetection dataclass
│   ├── face_quality.py       # FaceQualityScorer, QualityResult
│   ├── face_recognizer.py    # FaceRecognizer, OnnxFaceRecognizer
│   ├── insightface_backend.py# InsightFace wrapper, inspect_model_pack
│   └── pose_estimator.py     # PoseEstimator (5-landmark heuristic)
│
├── tracking/
│   ├── track.py              # Track, BestCapture dataclasses
│   └── iou_tracker.py        # IouTracker, iou(), center_distance()
│
├── storage/
│   ├── db.py                 # SQLAlchemy session management
│   ├── models.py             # ORM models (Person, Camera, Track, etc.)
│   ├── repository.py         # CRUD operations
│   ├── qdrant_store.py       # Qdrant vector store + memory fallback
│   └── file_store.py         # File I/O for crops & aligned
│
├── api/
│   ├── main.py               # FastAPI app, state initialization
│   ├── schemas.py            # Pydantic models
│   ├── routes_process.py     # POST /process/video
│   ├── routes_search.py      # POST /search/face
│   ├── routes_persons.py     # GET/PATCH /persons
│   └── routes_events.py      # GET /events, GET /tracks/{id}
│
├── ui/
│   └── streamlit_app.py      # Streamlit web UI
│
└── utils/
    ├── alignment.py           # norm_crop, l2_normalize, mean_embedding
    ├── drawing.py             # draw_tracks, FpsMeter, DrawTrack
    ├── image_utils.py         # crop_bbox, safe_imwrite
    ├── logging_utils.py       # setup_logging
    ├── perf_logger.py         # PerfLogger (JSONL)
    ├── roi.py                 # load/save ROI config, bbox_center_inside_roi
    └── time_utils.py          # utc_now, utc_iso
```

---

*Tài liệu này được tạo từ phân tích mã nguồn đầy đủ của dự án Face CCTV POC. Mọi thông số threshold có thể được tùy chỉnh qua file `.env`.*