# Edge AI Attendance System - Implementation Plan

## Overview

Smart attendance system using face recognition optimized for edge deployment on NVIDIA Jetson Nano.

### Key Features
- Real-time face detection and recognition
- Anti-spoofing protection (liveness detection)
- Employee enrollment with multiple face angles
- Attendance tracking with timestamps
- Admin dashboard for management
- REST API and WebSocket streaming

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Face Pipeline                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────────────┐ │
│  │ Face         │   │ Face         │   │ Anti-Spoofing        │ │
│  │ Detection    │──▶│ Alignment    │──▶│ Check                │ │
│  │ (RetinaFace) │   │ (5-point)    │   │ (MiniFASNet)         │ │
│  └──────────────┘   └──────────────┘   └──────────┬───────────┘ │
│                                                    │             │
│                                        ┌───────────▼───────────┐ │
│                                        │ Face Recognition      │ │
│                                        │ (ArcFace-MobileFace)  │ │
│                                        └───────────┬───────────┘ │
│                                                    │             │
│                                        ┌───────────▼───────────┐ │
│                                        │ Embedding Matching    │ │
│                                        │ (Cosine Similarity)   │ │
│                                        └───────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Attendance Logic                            │
├─────────────────────────────────────────────────────────────────┤
│  • Match face to employee database                               │
│  • Check for duplicate attendance (cooldown period)              │
│  • Record attendance with timestamp                              │
│  • Notify via WebSocket                                          │
└─────────────────────────────────────────────────────────────────┘
```

## Models Specification

| Model | Task | Input Size | Precision | Target FPS |
|-------|------|------------|-----------|------------|
| RetinaFace-MobileNet | Face Detection | 320x320 | FP16 | 30+ |
| ArcFace-MobileFaceNet | Face Recognition | 112x112 | FP16 | 50+ |
| MiniFASNet | Anti-Spoofing | 80x80 | FP16 | 100+ |

### Combined Pipeline Target
- **Full Pipeline FPS**: 15-20
- **End-to-end Latency**: <70ms
- **Memory Usage**: <2.5GB

## Database Schema

```
┌─────────────────┐       ┌─────────────────┐
│   employees     │       │  face_embeddings │
├─────────────────┤       ├─────────────────┤
│ id (PK)         │──┐    │ id (PK)         │
│ employee_id     │  │    │ employee_id (FK)│──┐
│ name            │  └───▶│ embedding       │  │
│ department      │       │ angle           │  │
│ email           │       │ created_at      │  │
│ phone           │       └─────────────────┘  │
│ photo_url       │                            │
│ is_active       │       ┌─────────────────┐  │
│ created_at      │       │  attendance     │  │
│ updated_at      │       ├─────────────────┤  │
└─────────────────┘       │ id (PK)         │  │
                          │ employee_id (FK)│◀─┘
                          │ check_in_time   │
                          │ check_out_time  │
                          │ confidence      │
                          │ spoofing_score  │
                          │ created_at      │
                          └─────────────────┘
```

## API Endpoints

### Authentication
- `POST /auth/login` - Admin login
- `POST /auth/refresh` - Refresh token

### Recognition
- `POST /recognize` - Recognize face from image
- `POST /recognize/stream` - Process frame from stream
- `WebSocket /ws/recognize` - Real-time recognition stream

### Enrollment
- `POST /enroll/start` - Start enrollment session
- `POST /enroll/capture` - Capture face for enrollment
- `POST /enroll/complete` - Complete enrollment
- `DELETE /enroll/{employee_id}` - Remove employee face data

### Employees
- `GET /employees` - List employees
- `GET /employees/{id}` - Get employee details
- `POST /employees` - Create employee
- `PUT /employees/{id}` - Update employee
- `DELETE /employees/{id}` - Delete employee

### Attendance
- `GET /attendance` - List attendance records
- `GET /attendance/today` - Today's attendance
- `GET /attendance/report` - Generate report
- `GET /attendance/stats` - Attendance statistics

### System
- `GET /health` - Health check
- `GET /metrics` - Performance metrics
- `GET /metrics/system` - System info

## Implementation Phases

### Phase 2.1: Project Setup
- [x] Create directory structure
- [x] Setup pyproject.toml
- [x] Create Makefile
- [ ] Create __init__.py files

### Phase 2.2: Face Detection
- [ ] Implement RetinaFace detector
- [ ] Face alignment (5-point landmarks)
- [ ] ONNX export script
- [ ] TensorRT conversion

### Phase 2.3: Face Recognition
- [ ] Implement ArcFace recognizer
- [ ] Embedding extraction
- [ ] Cosine similarity matching
- [ ] ONNX export script

### Phase 2.4: Anti-Spoofing
- [ ] Implement MiniFASNet
- [ ] Liveness score calculation
- [ ] Integration with pipeline

### Phase 2.5: Face Pipeline
- [ ] Combine detection + alignment + recognition
- [ ] Implement batch processing
- [ ] Embedding database management
- [ ] Performance optimization

### Phase 2.6: Database
- [ ] SQLAlchemy models
- [ ] Alembic migrations
- [ ] Repository pattern
- [ ] Async operations

### Phase 2.7: FastAPI Backend
- [ ] Create API routes
- [ ] WebSocket streaming
- [ ] Authentication (JWT)
- [ ] Error handling

### Phase 2.8: React Frontend
- [ ] Recognition page
- [ ] Enrollment wizard
- [ ] Employee management
- [ ] Attendance reports
- [ ] Admin dashboard

### Phase 2.9: Docker & Deployment
- [ ] Training Dockerfile
- [ ] Jetson Dockerfile
- [ ] Docker Compose
- [ ] Deployment scripts

## File Structure

```
edge-ai-attendance/
├── src/
│   ├── models/
│   │   ├── face_detection/
│   │   │   ├── retinaface.py       # RetinaFace TensorRT
│   │   │   ├── anchor.py           # Anchor generation
│   │   │   └── postprocess.py      # NMS, decode
│   │   ├── face_recognition/
│   │   │   ├── arcface.py          # ArcFace TensorRT
│   │   │   ├── embedding_store.py  # Embedding database
│   │   │   └── matcher.py          # Face matching
│   │   └── anti_spoofing/
│   │       └── minifasnet.py       # Anti-spoofing model
│   ├── inference/
│   │   ├── face_pipeline.py        # Full recognition pipeline
│   │   ├── face_aligner.py         # Face alignment
│   │   └── attendance_tracker.py   # Attendance state
│   └── api/
│       ├── main.py                 # FastAPI app
│       ├── deps.py                 # Dependencies
│       ├── schemas/
│       │   ├── employee.py
│       │   ├── attendance.py
│       │   └── recognition.py
│       └── routes/
│           ├── recognition.py      # POST /recognize
│           ├── enrollment.py       # Enrollment flow
│           ├── employees.py        # Employee CRUD
│           ├── attendance.py       # Attendance API
│           └── metrics.py          # System metrics
├── database/
│   ├── base.py                     # Database setup
│   ├── models.py                   # SQLAlchemy models
│   └── migrations/                 # Alembic migrations
├── training/
│   ├── configs/
│   │   ├── retinaface.yaml
│   │   └── arcface.yaml
│   └── scripts/
│       ├── download_models.py
│       ├── train_detector.py
│       ├── train_recognizer.py
│       ├── export_onnx.py
│       └── convert_tensorrt.py
├── frontend/
│   └── src/
│       ├── pages/
│       │   ├── Recognition.tsx
│       │   ├── Enrollment.tsx
│       │   ├── Employees.tsx
│       │   ├── Attendance.tsx
│       │   └── Dashboard.tsx
│       ├── stores/
│       │   └── attendanceStore.ts
│       └── components/
│           ├── FaceCamera.tsx
│           ├── EnrollmentWizard.tsx
│           └── AttendanceTable.tsx
├── docker/
│   ├── Dockerfile.training
│   ├── Dockerfile.jetson
│   └── docker-compose.yml
├── models/                         # Model files
├── data/                           # Dataset
├── pyproject.toml
├── Makefile
└── README.md
```

## Enrollment Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                     Enrollment Process                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  1. Start Session                                                │
│     └── Create employee record                                   │
│     └── Initialize enrollment state                              │
│                                                                  │
│  2. Capture Faces (5 angles)                                     │
│     ├── Front face                                               │
│     ├── Left profile (30°)                                       │
│     ├── Right profile (30°)                                      │
│     ├── Look up (15°)                                            │
│     └── Look down (15°)                                          │
│                                                                  │
│  3. For each capture:                                            │
│     └── Detect face                                              │
│     └── Check quality (blur, lighting, size)                     │
│     └── Extract embedding                                        │
│     └── Store in database                                        │
│                                                                  │
│  4. Complete Enrollment                                          │
│     └── Verify all angles captured                               │
│     └── Calculate average embedding                              │
│     └── Activate employee                                        │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Recognition Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                    Recognition Process                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  1. Receive Frame                                                │
│     └── From webcam / RTSP / uploaded image                      │
│                                                                  │
│  2. Face Detection                                               │
│     └── RetinaFace detect faces                                  │
│     └── Filter by confidence > 0.7                               │
│     └── Get bounding boxes + landmarks                           │
│                                                                  │
│  3. For each detected face:                                      │
│     ├── Align face using landmarks                               │
│     ├── Anti-spoofing check                                      │
│     │   └── If score < 0.5: reject as spoof                      │
│     ├── Extract embedding (ArcFace)                              │
│     └── Match against database                                   │
│         └── Cosine similarity threshold: 0.4                     │
│                                                                  │
│  4. If matched:                                                  │
│     └── Check cooldown (prevent duplicate check-in)              │
│     └── Record attendance                                        │
│     └── Send WebSocket notification                              │
│                                                                  │
│  5. Return results                                               │
│     └── Employee info, confidence, attendance status             │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Performance Optimization

### For Jetson Nano
1. Use FP16 precision for all models
2. Batch face embeddings when multiple faces
3. Keep embeddings in GPU memory
4. Use async database operations
5. Limit concurrent WebSocket connections
6. Frame skip for high FPS sources

### Memory Management
- Max 100 employees in memory cache
- LRU cache for embeddings
- Periodic cache refresh
- Stream frame buffer limit

## Security Considerations

1. **Anti-Spoofing**: Reject printed photos, screen displays
2. **Embedding Security**: Encrypt face embeddings at rest
3. **API Authentication**: JWT with role-based access
4. **Audit Logging**: Track all attendance operations
5. **GDPR Compliance**: Employee consent, data deletion

## Testing Strategy

1. **Unit Tests**: Model inference, embedding matching
2. **Integration Tests**: Full pipeline, API endpoints
3. **Performance Tests**: FPS, latency under load
4. **Accuracy Tests**: Recognition rate, FAR/FRR
