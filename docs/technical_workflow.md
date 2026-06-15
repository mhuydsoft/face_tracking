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
| `VideoFileSource` | `app/pipeline/frame_source.py` | Đọc frame từ video file (`FramePacket` dataclass) |
| `RealtimeCameraSource` | `app/pipeline/frame_source.py` | Capture realtime thread-safe với buffer size = 1 |
| `PipelineResult` | `app/pipeline/face_pipeline.py` | Dataclass kết quả pipeline: annotated_frame, latency, fps, metrics |
| `VideoRunResult` | `app/pipeline/video_runner.py` | Dataclass kết quả video processing: frames_read, frames_processed, output_path |

### 2.3 Tracking

| Module | File | Chức năng |
|--------|------|-----------|
| `Track` | `app/tracking/track.py` | Data class cho một track: captures, embeddings, identity state |
| `BestCapture` | `app/tracking/track.py` | Capture tốt nhất của track (top-K theo quality score) |
| `IouTracker` | `app/tracking/iou_tracker.py` | Tracker dùng IoU + center distance + Hungarian algorithm |
| `TrackerUpdate` | `app/tracking/iou_tracker.py` | Dataclass kết quả update: matched, created, finalized, active |
| `iou()` | `app/tracking/iou_tracker.py` | Tính Intersection over Union |
| `normalized_center_distance()` | `app/tracking/iou_tracker.py` | Khoảng cách center chuẩn hóa theo scale |

### 2.4 Models (AI Inference)

| Module | File | Chức năng |
|--------|------|-----------|
| `InsightFaceBackend` | `app/models/insightface_backend.py` | Wrapper InsightFace: load model pack, detect faces (SCRFD) |
| `FaceDetection` | `app/models/face_detector.py` | Data class cho một detection: bbox, landmarks, embedding, quality_result, reject_reason |
| `FaceQualityScorer` | `app/models/face_quality.py` | Tính quality score composite từ nhiều metrics |
| `QualityResult` | `app/models/face_quality.py` | Data class chứa các sub-scores và `as_dict()` |
| `FaceRecognizer` | `app/models/face_recognizer.py` | Dual-path recognizer (InsightFace + ONNX) |
| `OnnxFaceRecognizer` | `app/models/face_recognizer.py` | ONNX Runtime inference cho glintr100 (blobFromImage, l2_normalize) |
| `PoseEstimator` | `app/models/pose_estimator.py` | Estimate frontal face score từ 5 landmarks |

### 2.5 Storage

| Module | File | Chức năng |
|--------|------|-----------|
| `Repository` | `app/storage/repository.py` | CRUD PostgreSQL qua SQLAlchemy (persons, cameras, tracks, captures, events) |
| `QdrantStore` | `app/storage/qdrant_store.py` | Vector search (Qdrant hoặc in-memory fallback). `upsert_embedding()`, `search()`, `update_embedding_payload()`, `list_person_vectors()` |
| `VectorSearchResult` | `app/storage/qdrant_store.py` | Dataclass kết quả search: embedding_id, person_id, similarity, payload |
| `FileStore` | `app/storage/file_store.py` | Lưu crop và aligned images xuống disk (`save_capture_images()`) |
| `Database` | `app/storage/db.py` | Session management cho SQLAlchemy |

### 2.6 Utils

| Module | File | Chức năng |
|--------|------|-----------|
| `Alignment` | `app/utils/alignment.py` | ArcFace alignment (estimate_norm, norm_crop), l2_normalize, mean_embedding |
| `Drawing` | `app/utils/drawing.py` | Vẽ bbox, label, FPS, latency lên frame (`draw_tracks`, `FpsMeter`, `DrawTrack`) |
| `ROI` | `app/utils/roi.py` | Load/save camera ROI polygon từ JSON, kiểm tra bbox inside ROI |
| `PerfLogger` | `app/utils/perf_logger.py` | Ghi metrics từng frame ra JSONL |
| `Image Utils` | `app/utils/image_utils.py` | Crop bbox, safe imwrite |
| `Logging Utils` | `app/utils/logging_utils.py` | setup_logging helper |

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
  → Vòng lặp for each frame (tqdm progress bar):
      1. Nếu frame_index % stride == 0:
          → FacePipeline.process_frame() → full pipeline
      2. Nếu không:
          → FacePipeline.annotate_frame() → chỉ vẽ annotation dùng tracks hiện tại
      3. writer.write(annotated_frame)
      4. Nếu display: cv2.imshow()
  → Kết thúc: pipeline.close(video_path) (finalize all tracks) → writer.release() → source.release()
```

**Stride mechanism**: Giảm tải xử lý bằng cách chỉ process frame theo tỉ lệ `process_fps`. Các frame skip vẫn được annotate với trạng thái track hiện tại, đảm bảo output video mượt.

Output: `VideoRunResult` chứa `frames_read`, `frames_processed`, `output_path`.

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
  → Kết thúc: pipeline.close(video_path=None) → frame_source.stop() → destroy windows
```

**Latest-frame strategy**: Không dùng queue, chỉ giữ frame mới nhất. Nếu processing chậm hơn capture, frame cũ bị drop tự động (`RealtimeCameraSource` dùng `threading.Lock` + `latest` field).

### 3.3 FacePipeline.process_frame() — Pipeline Lõi

```python
def process_frame(frame, frame_index, timestamp):
    1. Ghi nhận start time (perf_counter)
    2. InsightFaceBackend.detect(frame) → list[FaceDetection]
        └─ Chạy SCRFD detection model (InsightFaceApp.get())
        └─ Output: bbox (x1,y1,x2,y2), det_score, landmarks_5 (optional), embedding (optional)
        └─ Filter by detection_threshold (mặc định 0.5)
    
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
        └─ Output: matched (list[tuple[Track, FaceDetection]]), created, finalized, active
    
    5. for each track in update.created:
        └─ _register_track(track) → INSERT vào PostgreSQL tracks table + event "APPEAR"
    
    6. for each (track, detection) in update.matched:
        └─ _handle_visible_track(frame, frame_index, timestamp, track, detection)
            (Chi tiết ở phần Handle Visible Track)
    
    7. for each track in update.finalized:
        └─ finalize_track(track, video_path)
            (Chi tiết ở phần Finalize Track)
    
    8. Tính latency, FPS (FpsMeter.tick())
    9. Annotate frame với draw_tracks() + ROI polygon + camera label
    10. Ghi perf metrics ra JSONL (PerfLogger.write())
    11. Return PipelineResult
```

### 3.4 _handle_visible_track() — Xử Lý Track Đang Active

```python
def _handle_visible_track(frame, frame_index, timestamp, track, detection):
    1. Nếu track chưa có db_id → _register_track()
    
    2. Tính quality score (dùng detection.quality_result nếu đã có từ _filter_detections)
    
    3. Crop raw face từ bbox → crop_bbox()
    
    4. ArcFace alignment: norm_crop() với 5 landmarks
        └─ estimate_norm() → estimateAffinePartial2D(landmarks, ARCFACE_DST)
        └─ warpAffine → aligned 112×112
        └─ Nếu không có landmarks: fallback resize crop
    
    5. Nếu pass quality gate (None return từ _passes_quality_gate):
        └─ recognizer.embed_aligned(aligned) → embedding vector (512-d)
        └─ Ưu tiên InsightFace recognition model (get_feat/get_embedding)
        └─ Fallback: ONNX glintr100 → l2_normalize
        └─ Nếu embedding vẫn None → dùng detection.embedding từ InsightFace
    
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
              (Kiểm tra person tồn tại trong DB; nếu display_code khớp nhưng id khác thì
               sửa Qdrant payload để match với DB, log "Repaired Qdrant match")
            - track.set_identity(person_id, label, similarity, state)
            - Tạo event "MATCH" (chỉ 1 lần, qua flag track.metadata["match_event_sent"])
            - _upsert_track_embedding() → upsert mean embedding vào Qdrant (source="CCTV_CROP")
              (Chỉ upsert nếu mean_quality >= auto_enroll_min_quality và chưa upsert trước đó)
    
    7. Nếu không accepted và auto_enroll_unknown và mean_quality >= auto_enroll_min_quality:
        └─ _auto_enroll_unknown(track, track_embedding)
            - repository.next_person_code("UNKNOWN") → "UNKNOWN_000001"
            - repository.create_person()
            - track.set_identity()
            - qdrant.upsert_embedding() (source="AUTO_ENROLL")
            - Tạo event "UNKNOWN_CREATED"
            - Set flag track.metadata["unknown_created"] = True
```

### 3.6 Match Decision Algorithm

```python
def _accepted_match(track, results, final):
    1. Nếu không có results → None
    
    2. Lấy top1
    
    3. Tìm top_known đầu tiên có person_type != UNKNOWN (và != None)
    
    4. Nếu tồn tại top_known AND similarity >= known_match_threshold:
        └─ candidate = top_known (ưu tiên KNOWN hơn UNKNOWN)
    5. Ngược lại: candidate = top1
    
    6. Xác định threshold:
        └─ Nếu candidate là KNOWN → known_match_threshold (0.55)
        └─ Nếu candidate là UNKNOWN → unknown_match_threshold (0.60)
    
    7. Nếu candidate.similarity < threshold → None (chưa đủ tự tin)
    
    8. Tìm top2 khác person_id với candidate:
        └─ Nếu candidate là KNOWN: top2 cũng phải là KNOWN
        └─ Nếu tồn tại AND (top1.similarity - top2.similarity) < top1_top2_margin → None (không đủ margin)
    
    9. Stable match check:
        └─ Nếu final=True hoặc candidate là KNOWN → accept ngay
        └─ Nếu candidate là UNKNOWN:
            - track.update_candidate_history(candidate_id, stable_match_count)
            - Chỉ accept khi count >= stable_match_count (cần nhiều frame match liên tiếp)
    
    10. Return candidate hoặc None
```

**Logic chính**: Ưu tiên match KNOWN hơn UNKNOWN. Đòi hỏi similarity threshold cao hơn cho UNKNOWN (0.60) so với KNOWN (0.55). Yêu cầu stable match cho UNKNOWN.

### 3.7 _resolve_match_person() — Đồng Bộ Qdrant với PostgreSQL

```python
def _resolve_match_person(result):
    1. Nếu repository không available → return result (không sync)
    
    2. repository.get_person(result.person_id)
    3. Nếu None và có person_code → repository.get_person_by_display_code(code)
    
    4. Nếu person không tồn tại trong DB:
        └─ Log warning "Qdrant match points to missing person_id"
        └─ Set result.person_id = None, result.payload["person_id"] = None
        └─ Return result (drop FK)
    
    5. Nếu person.id != result.person_id (Qdrant payload lỗi thời):
        └─ Cập nhật result với person DB data (person_id, person_code, person_name, person_type)
        └─ qdrant.update_embedding_payload() → sửa payload trên Qdrant
        └─ Log "Repaired Qdrant match"
    
    6. Return result đã resolved
```

### 3.8 _upsert_track_embedding() — Upsert Embedding Sau Match

```python
def _upsert_track_embedding(track, track_embedding, source, person_payload):
    1. Nếu track.metadata["mean_embedding_upserted"] đã set → return (chỉ upsert 1 lần)
    2. Nếu track.mean_quality < auto_enroll_min_quality → return (không đủ quality)
    3. Build payload với person_id, person_code, person_name, person_type, capture_id, track_id, camera_id, quality_score, source, created_at
    4. qdrant.upsert_embedding(track_embedding, payload=payload)
    5. Set track.metadata["mean_embedding_upserted"] = True
```

### 3.9 Finalize Track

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

### 3.10 Annotate Frame

```
draw_tracks():
  └─ Vẽ ROI polygon nếu có
  └─ for each active track:
      └─ Vẽ bbox (màu xanh cho KNOWN, cam cho UNKNOWN/LOW_QUALITY)
      └─ Label: track_code + label + similarity + quality
  └─ Vẽ FPS + latency ở góc trên bên trái
  └─ Vẽ camera_id
  └─ Trả về frame đã annotated (thao tác trên copy, không mutate frame gốc)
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
   (Greedy: sort costs tăng dần, pick pairs không overlap)

4. Filter matches:
   - iou < threshold AND center_distance > 0.45 → reject match
   - cost > 0.85 → reject match

5. Kết quả:
   - matched: (track, detection) pairs → update_detection()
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
- Khi có capture mới: `add_capture(BestCapture, top_k)` → append → sort → del best_captures[top_k:]
- `good_embeddings(min_quality_score)` chỉ lấy captures có quality >= threshold và có embedding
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
| **BrightnessScore** | Mean pixel intensity (80-180 ideal, dưới 80 linear, trên 180 linear) | 0.0 – 1.0 |
| **DetectionScore** | Trực tiếp từ det_score (clip 0-1) | 0.0 – 1.0 |
| **LandmarkScore** | Inside ratio (0.45), eye ratio (0.20), mouth ratio (0.15), vertical order (0.10), collapsed (0.10) | 0.0 – 1.0 |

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

Nếu bất kỳ threshold nào không đạt, face bị reject và không vào tracker. `FaceDetection.reject_reason` được set với lý do reject tương ứng.

---

## 6. Luồng Lưu Trữ (Storage Flow)

### 6.1 Phân Biệt PostgreSQL vs Qdrant

| Tiêu chí | PostgreSQL | Qdrant |
|-----------|------------|--------|
| **Mục đích** | Lưu dữ liệu có cấu trúc (metadata, quan hệ, lịch sử) | Lưu vector embeddings + payload để similarity search |
| **Dữ liệu chính** | persons, cameras, tracks, face_captures, face_events | 512-D face embeddings + payload (person_id, source, ...) |
| **Kiểu truy vấn** | SQL: SELECT, JOIN, filter theo thời gian/loại/ID | Cosine similarity search: "tìm face giống nhất" |
| **Quan hệ** | Có foreign keys (track → camera, capture → track, ...) | Phi quan hệ, chỉ lưu payload kèm vector |
| **Số collection/table** | **5 tables** (persons, cameras, tracks, face_captures, face_events) | **1 collection** (`face_embeddings`) |
| **Fallback khi offline** | In-memory fallback (IDs tự sinh, log ra console) | In-memory dict (`memory: dict[str, tuple[np.ndarray, dict]]`) |
| **Vai trò trong pipeline** | Lưu kết quả nhận dạng, track history, events để query sau | Lưu embeddings để search/match face, enroll gallery |

**Tóm tắt**: PostgreSQL lưu **ai, khi nào, ở đâu** (structured metadata). Qdrant lưu **face này giống ai** (vector similarity). Cả hai đều có fallback in-memory.

### 6.2 PostgreSQL — 5 Tables Chi Tiết

```sql
-- 1. persons: Thông tin nhân sự (KNOWN / UNKNOWN)
--    Lưu: mã hiển thị, tên, loại (KNOWN/UNKNOWN), nhóm (STAFF/UNKNOWN), trạng thái
persons:    id (PK UUID), display_code (UNIQUE), name, person_type, group_type, 
            status, created_at, updated_at

-- 2. cameras: Thông tin camera
--    Lưu: mã camera, tên, site, vị trí, hướng, source URL
cameras:    id (PK UUID), camera_code (UNIQUE), name, site_name, location, 
            direction, source_url, created_at, updated_at

-- 3. tracks: Mỗi track là một lần xuất hiện của một khuôn mặt
--    Lưu: thời gian bắt đầu/kết thúc, frame range, kết quả nhận dạng cuối cùng
tracks:     id (PK UUID), track_code, camera_id (FK→cameras), source_type, source_name,
            start_time, end_time, frame_start, frame_end,
            final_person_id (FK→persons), final_label, final_similarity,
            status, best_capture_id, created_at, updated_at

-- 4. face_captures: Mỗi capture là một frame capture của một track
--    Lưu: quality scores đầy đủ (6 sub-scores), bbox, đường dẫn file ảnh
face_captures: id (PK UUID), track_id (FK→tracks), camera_id (FK→cameras), 
               person_id (FK→persons), timestamp, frame_index,
               bbox_x1, bbox_y1, bbox_x2, bbox_y2,
               det_score, quality_score, sharpness_score, brightness_score,
               size_score, pose_score, landmark_score,
               crop_path, aligned_path, embedding_id, created_at

-- 5. face_events: Log tất cả sự kiện quan trọng
--    Lưu: loại event (APPEAR/MATCH/UNKNOWN_CREATED/LOW_QUALITY), 
--          thông tin kèm theo, đường dẫn ảnh/video
face_events: id (PK UUID), event_type, camera_id (FK→cameras), track_id (FK→tracks),
             person_id (FK→persons), timestamp, frame_index,
             label, similarity, image_path, video_path, message, created_at
```

**Tổng cộng: 5 tables** — mỗi table có `id (UUID PK)` + `created_at`/`updated_at` timestamps. Track và Person có quan hệ `camera` và `final_person` qua SQLAlchemy relationship.

### 6.3 Qdrant — 1 Collection

- **Collection**: `face_embeddings` (Cosine distance, 512-dimensional vectors)
- **Payload chứa**: person_id, person_code, person_name, person_type, capture_id, track_id, camera_id, quality_score, source, image_path, created_at, embedding_id
- **Sources**: `GALLERY` (enroll ảnh từ thư mục), `CCTV_CROP` (track match thành công), `AUTO_ENROLL` (unknown tự động)
- **Methods**:
  - `upsert_embedding(embedding, payload)` → upsert vào Qdrant + in-memory dict
  - `search(embedding, top_k=5)` → search cosine similarity (Qdrant hoặc memory fallback)
  - `update_embedding_payload(embedding_id, fields)` → update payload cho 1 embedding
  - `update_person_payload(person_id, fields)` → update payload cho tất cả embedding của 1 person
  - `list_person_vectors(person_id, limit)` → liệt kê vectors của 1 person

### 6.4 File Store Output Structure

```
outputs/
├── crops/                      Raw face crops (jpg)
│   └── Track_001/
│       ├── Track_001_frame_00000001_q_0.85.jpg
│       └── ...
├── aligned/                    Aligned 112×112 faces (jpg)
│   └── Track_001/
│       ├── Track_001_frame_00000001_q_0.85.jpg
│       └── ...
├── annotated_videos/           Output MP4
│   └── test_annotated.mp4
├── logs/
│   ├── perf/                   JSONL per-frame metrics
│   │   └── (camera_id)_(source_type).jsonl
│   └── app.log                 Application log
└── snapshots/                  ROI snapshots
```

### 6.5 Graceful Degradation

Hệ thống vẫn hoạt động khi PostgreSQL hoặc Qdrant không available:
- PostgreSQL: dùng in-memory fallback cho IDs, log events ra console (`Repository(settings)` check `self.available`)
- Qdrant: dùng in-memory dict (`self.memory`) cho vector search, log warning khi Qdrant fail
- File store: luôn available (filesystem)
- Models: GPU fallback → CPU nếu CUDAExecutionProvider không available
- InsightFace load: fallback nếu `allowed_modules` không support → load full model pack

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
      5. norm_crop() → ArcFace alignment (với landmarks + bbox)
      6. embed_aligned() → embedding (fallback detection.embedding)
      7. qdrant.upsert_embedding() (payload với source="GALLERY", camera_id="GALLERY")
  → Output: số embeddings đã enroll (int)
```

---

## 8. REST API Endpoints

| Method | Path | Chức năng | Parameters |
|--------|------|-----------|------------|
| GET | `/health` | Health check | - (trả về status, database health, qdrant health) |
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

Presets được định nghĩa trong `PRESETS` dict ở `app/config.py` và áp dụng qua `Settings.with_preset()`.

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
| `MIN_QUALITY_SCORE` | 0.55 | Composite quality threshold cho detection gate |
| `TRACK_IOU_THRESHOLD` | 0.3 | IoU threshold cho Hungarian matching |
| `TRACK_MAX_MISSED_FRAMES` | 20 | Số frame miss tối đa trước khi finalize |
| `DETECTION_THRESHOLD` | 0.5 | Min detection score từ SCRFD |
| `MAX_FACES_PER_FRAME` | 5 | Giới hạn số face xử lý mỗi frame |
| `TOP_K_CROPS_PER_TRACK` | 5 | Số best captures giữ lại mỗi track |
| `MIN_GOOD_CROPS_TO_RECOGNIZE` | 3 | Số crops tối thiểu để bắt đầu recognition |

---

## 11. Event Types

| Event Type | Ý nghĩa | Ghi chú |
|------------|---------|---------|
| `APPEAR` | Track mới xuất hiện | Khi track được tạo, db_id được set |
| `MATCH` | Track match với person (KNOWN/UNKNOWN) | Chỉ 1 lần/track (guard bởi `match_event_sent` flag) |
| `UNKNOWN_CREATED` | Auto-enroll unknown person | Khi không match nhưng đủ quality, guard bởi `unknown_created` flag |
| `LOW_QUALITY` | Track kết thúc không đủ quality | Không thể nhận dạng, finalize với LOW_QUALITY state |

---

## 12. Data Flow Diagram

```
                    ┌─────────────────────────────────────────────┐
                    │              Frame Source                   │
                    │  (VideoFileSource / RealtimeCameraSource)   │
                    │  Output: FramePacket {frame, frame_index,   │
                    │           timestamp_monotonic}              │
                    └───────────────────┬─────────────────────────┘
                                        │ frame + frame_index
                                        ▼
                    ┌─────────────────────────────────────────────┐
                    │         InsightFaceBackend.detect()         │
                    │         (SCRFD ONNX Model)                  │
                    │  Filter by detection_threshold (0.5)       │
                    └───────────────────┬─────────────────────────┘
                                        │ List[FaceDetection]
                                        ▼
                    ┌─────────────────────────────────────────────┐
                    │            _filter_detections()             │
                    │  ┌─────────┐      ┌──────────────────┐     │
                    │  │ ROI     │─────▶│ FaceQualityScorer │     │
                    │  │ Check   │      │ + _passes_quality │     │
                    │  └─────────┘      │   Gate (6 checks) │     │
                    │                   └────────┬──────────┘     │
                    │              accepted      │ rejected        │
                    │              + sort+RANK    │ (ghi reject_   │
                    │              + max_faces    │  reason)       │
                    └─────────────────────────────┼─────────────────┘
                                                  │ accepted faces
                                                  ▼
                    ┌─────────────────────────────────────────────┐
                    │          IouTracker.update()                │
                    │  ┌──────────┐   ┌───────────────────┐      │
                    │  │ Hungarian│   │ 0.7*(1-IoU) +     │      │
                    │  │ Matching │   │ 0.3*CenterDist    │      │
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
           │  │ Crop &   │  │ Embed    │  │ Save to FileStore    │  │
           │  │ Align    │  │ (Insight │  │ (crop_path,          │  │
           │  │ (112×112)│  │ / ONNX   │  │  aligned_path)       │  │
           │  │ norm_crop│  │ glintr)  │  │ + PostgreSQL Capture │  │
           │  └──────────┘  └────┬─────┘  │ + Top-K Selection    │  │
           │                     │        └──────────────────────┘  │
           │                     ▼                                   │
           │  ┌────────────────────────────────────────────────────┐ │
           │  │  Periodic Recognition (every recognition_interval) │ │
           │  │  ┌──────────┐  ┌──────────┐  ┌────────────────┐  │ │
           │  │  │ Mean     │  │ Qdrant   │  │ _accepted_     │  │ │
           │  │  │ Embedding│─▶│ Search   │─▶│ match()        │  │ │
           │  │  │ (top-K)  │  │ (top-5)  │  │ (thresholds    │  │ │
           │  │  └──────────┘  └────┬─────┘  │  + stable      │  │ │
           │  │                     │         │  check)        │  │ │
           │  │              ┌──────┴──────┐  └────────┬───────┘  │ │
           │  │              │ Matched     │           │           │ │
           │  │              │ _assign_    │    ┌──────┴──────┐    │ │
           │  │              │ match()     │    │ No Match +  │    │ │
           │  │              │ ├─resolve   │    │ Auto Enroll │    │ │
           │  │              │ │ person    │    │ → UNKNOWN   │    │ │
           │  │              │ ├─upsert    │    │ Person       │    │ │
           │  │              │ │ embedding │    └─────────────┘    │ │
           │  │              │ └─MATCH     │                       │ │
           │  │              │   event     │                       │ │
           │  │              └─────────────┘                       │ │
           │  └────────────────────────────────────────────────────┘ │
           └─────────────────────────────────────────────────────────┘
                                        ▼
                    ┌─────────────────────────────────────────────┐
                    │            finalize_track()                 │
                    │  ├─ Force final recognition nếu CHECKING    │
                    │  │  (đủ good embeddings → recognize;       │
                    │  │   không đủ → LOW_QUALITY event)         │
                    │  ├─ Update track status in PostgreSQL      │
                    │  └─ Log LOW_QUALITY nếu không đủ crops    │
                    └─────────────────────────────────────────────┘
                                        ▼
                    ┌─────────────────────────────────────────────┐
                    │              Annotate Frame                 │
                    │  (draw_tracks: bbox, label, similarity,     │
                    │   quality, FPS, latency, camera_id, ROI)    │
                    └─────────────────────────────────────────────┘
                                        ▼
                    ┌─────────────────────────────────────────────┐
                    │           Write Perf Metrics JSONL          │
                    │  (PerfLogger.write() → {camera_id}.jsonl)  │
                    └─────────────────────────────────────────────┘
```

---

## 13. Processing Mode Comparison

| Aspect | Video Mode | Realtime Mode |
|--------|------------|---------------|
| Frame source | File (cv2.VideoCapture) | Camera/RTSP (thread daemon) |
| Frame format | `FramePacket` từ iterator | `FramePacket` từ `read_latest()` (thread-safe copy) |
| Processing | Stride-based skip | Rate-limited (min_interval = 1.0/process_fps) |
| Display | Optional OpenCV (`--display`) | Primary mode (mặc định True) |
| Output | Annotated MP4 (`mp4v` codec) | Live OpenCV window |
| Frame strategy | Sequential (mượt, tqdm progress) | Latest-frame (low latency, auto-drop) |
| End condition | File end hoặc 'q' | 'q' hoặc interrupt |

---

## 14. Model Pipeline Detail

### Detection Path

```
Frame (BGR) 
  → InsightFaceApp.get(frame)
    → SCRFD_10g ONNX model
    → Output: bbox[4], det_score, kps[5×2], embedding[512] (optional)
  → Filter by detection_threshold (default 0.5)
  → Wrap in FaceDetection dataclass (bbox, det_score, landmarks_5, embedding, 
                                      quality_result, reject_reason)
```

### Recognition Path (Dual)

```
Path 1: InsightFaceBackend.recognition_model.get_feat(aligned)
  └─ Ưu tiên nếu model loaded (get_feat → fallback get_embedding)
Path 2: OnnxFaceRecognizer.embed(aligned)
  └─ ONNX glintr100:
      1. resize(112×112, INTER_AREA)
      2. blobFromImage(scalefactor=1/127.5, mean=127.5, swapRB=True)
      3. session.run() → raw embedding
      4. l2_normalize()
  └─ Fallback khi InsightFace model không available

Fallback cuối: detection.embedding (từ InsightFace detect)
```

### Quality Scoring Path

```
Crop (bbox) + Landmarks (5pt) + det_score
  → SizeScore: piecewise linear based on face side (<40→0, 40-80→0-0.7, 80-100→0.7-1, >100→1)
  → PoseScore (PoseEstimator): roll + nose offset + mouth offset + eye ratio
  → SharpnessScore: Laplacian variance / 250 (need min 8px crop)
  → BrightnessScore: mean pixel intensity (80-180 ideal)
  → DetectionScore: clip(det_score, 0, 1)
  → LandmarkScore: inside ratio (0.45) + eye ratio (0.20) + mouth ratio (0.15) + vertical order (0.10) + collapsed (0.10)
  → Weighted sum: 0.30*Size + 0.25*Pose + 0.20*Sharpness + 0.10*Brightness + 0.10*Det + 0.05*Landmark
  → Clip(0, 1) → composite quality_score
```

---

## 15. Code Directory Reference

```
app/
├── cli.py                    # CLI entry point (argparse: video, realtime, enroll, inspect-models)
├── config.py                 # Settings dataclass, PRESETS dict, env loading
│
├── pipeline/
│   ├── face_pipeline.py      # Core pipeline: FacePipeline (process_frame, annotate_frame,
│   │                         #   _handle_visible_track, _recognize_track, _accepted_match,
│   │                         #   _assign_match, _resolve_match_person, _auto_enroll_unknown,
│   │                         #   _filter_detections, _passes_quality_gate, finalize_track,
│   │                         #   PipelineResult dataclass)
│   ├── frame_source.py       # VideoFileSource (iterator), RealtimeCameraSource (thread-safe),
│   │                         #   FramePacket dataclass
│   ├── video_runner.py       # Video orchestrator, stride calculation, VideoRunResult
│   └── realtime_runner.py    # Realtime orchestrator, rate limiting, OpenCV display
│
├── models/
│   ├── face_detector.py      # FaceDetection dataclass (bbox, det_score, landmarks_5,
│   │                         #   embedding, quality_result, reject_reason, width, height)
│   ├── face_quality.py       # FaceQualityScorer (composite scoring), QualityResult dataclass
│   ├── face_recognizer.py    # FaceRecognizer (dual-path), OnnxFaceRecognizer (ONNX glintr100)
│   ├── insightface_backend.py# InsightFace wrapper, lazy load, GPU/CPU fallback, detect()
│   └── pose_estimator.py     # PoseEstimator (5-landmark heuristic: roll, nose/mouth/eye)
│
├── tracking/
│   ├── track.py              # Track state machine, BestCapture, add_capture(), good_embeddings(),
│   │                         #   update_detection(), mark_missed(), update_candidate_history()
│   └── iou_tracker.py        # IouTracker (Hungarian/greedy), iou(), normalized_center_distance(),
│                             #   TrackerUpdate dataclass
│
├── storage/
│   ├── db.py                 # SQLAlchemy session management
│   ├── models.py             # ORM models (Person, Camera, Track, FaceCapture, FaceEvent),
│   │                         #   TimestampMixin, new_id(), now_utc()
│   ├── repository.py         # CRUD operations (create_track, create_capture, create_event,
│   │                         #   update_track_final, get_or_create_camera, next_person_code,
│   │                         #   create_person, get_person, get_person_by_display_code,
│   │                         #   list_persons, list_events, get_track_detail)
│   ├── qdrant_store.py       # QdrantStore (upsert, search, update_payload, list_person_vectors,
│   │                         #   memory fallback), VectorSearchResult dataclass
│   └── file_store.py         # FileStore (save_capture_images: crop + aligned)
│
├── api/
│   ├── main.py               # FastAPI app, startup event (init Repository, Qdrant, Backend,
│   │                         #   Recognizer), /health endpoint
│   ├── schemas.py            # Pydantic models
│   ├── routes_process.py     # POST /process/video
│   ├── routes_search.py      # POST /search/face
│   ├── routes_persons.py     # GET /persons, PATCH /persons/{id}
│   └── routes_events.py      # GET /events (filter: camera_id, person_id, start_time,
│                             #   end_time, limit), GET /tracks/{id}
│
├── ui/
│   └── streamlit_app.py      # Streamlit web UI
│
└── utils/
    ├── alignment.py           # estimate_norm(), norm_crop() (warpAffine or resize fallback),
    │                          #   l2_normalize(), mean_embedding(), ARCFACE_DST
    ├── drawing.py             # draw_tracks() (bbox, label, FPS, latency, ROI polygon, camera_id),
    │                          #   FpsMeter, DrawTrack dataclass
    ├── image_utils.py         # crop_bbox(), safe_imwrite()
    ├── logging_utils.py       # setup_logging (file + console handler)
    ├── perf_logger.py         # PerfLogger (write frame metrics to JSONL)
    ├── roi.py                 # load/save ROI config (JSON), get_camera_roi(),
    │                          #   bbox_center_inside_roi()
    └── time_utils.py          # utc_now(), utc_iso()
```

---

*Tài liệu này được tạo từ phân tích mã nguồn đầy đủ của dự án Face CCTV POC. Mọi thông số threshold có thể được tùy chỉnh qua file `.env`.*