# Edge AI Attendance System

A real-time face recognition attendance system optimized for edge deployment on NVIDIA Jetson Nano.

## Current Status (Updated: 2025-12-30)

| Component | Status | Details |
|-----------|--------|---------|
| Face Detection | **READY** | InsightFace buffalo_s (det_500m) |
| Face Recognition | **READY** | InsightFace buffalo_s (w600k_mbf) |
| INT8 Compression | **COMPLETED** | 158 MB -> 40 MB (75% reduction) |
| Jetson Deployment | **READY** | Scripts available |

### Model Files (Compressed INT8)
```
# Located in edge-ai-deployment/models/compressed/insightface_int8/
├── det_500m_int8.onnx (0.7 MB) - Face detection
├── w600k_mbf_int8.onnx (3.4 MB) - Face recognition
├── 2d106det_int8.onnx (1.4 MB) - 2D landmarks
├── genderage_int8.onnx (0.4 MB) - Gender/age estimation
└── 1k3d68_int8.onnx (35 MB) - 3D landmarks
Total: 40 MB (was 158 MB with buffalo_s, 326 MB with buffalo_l)
```

### Model Choice
- **buffalo_l** (326 MB) - Highest accuracy, original
- **buffalo_s** (158 MB) - High accuracy, smaller (SELECTED)
- **buffalo_s INT8** (40 MB) - Optimized for Jetson (RECOMMENDED)

## Features

- **Face Detection**: RetinaFace-MobileNet for fast and accurate face detection
- **Face Recognition**: ArcFace-MobileFaceNet for robust face embedding extraction
- **Anti-Spoofing**: MiniFASNet for liveness detection to prevent photo/video attacks
- **Multi-Angle Enrollment**: Capture faces from 5 angles for better recognition accuracy
- **Real-Time Processing**: Optimized for 15-20 FPS on Jetson Nano
- **Web Interface**: Modern React frontend for enrollment and attendance management

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Frontend (React)                     │
│   Recognition │ Enrollment │ Employees │ Attendance │ Dashboard
└───────────────────────────┬─────────────────────────────────┘
                            │ HTTP/WebSocket
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI Backend                        │
│  /recognize │ /enroll │ /employees │ /attendance │ /metrics │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                     Face Pipeline                           │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │ Detect   │→ │ Align    │→ │ Liveness │→ │ Recognize│   │
│  │RetinaFace│  │5-Point   │  │MiniFASNet│  │ ArcFace  │   │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘   │
└───────────────────────────┬─────────────────────────────────┘
                            │
              ┌─────────────┴─────────────┐
              ▼                           ▼
┌──────────────────────┐    ┌──────────────────────┐
│   Embedding Store    │    │      PostgreSQL      │
│   (Face Vectors)     │    │ (Employees, Records) │
└──────────────────────┘    └──────────────────────┘
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Face Detection | RetinaFace-MobileNet (TensorRT FP16) |
| Face Recognition | ArcFace-MobileFaceNet (TensorRT FP16) |
| Anti-Spoofing | MiniFASNet (TensorRT FP16) |
| Backend | FastAPI, SQLAlchemy, AsyncPG |
| Database | PostgreSQL |
| Frontend | React, Vite, TailwindCSS, Zustand |
| Deployment | Docker, NVIDIA Jetson |

## Requirements

### Training Server
- NVIDIA GPU with CUDA 12.x
- Python 3.10+
- PyTorch 2.x

### Deployment (Jetson Nano)
- NVIDIA Jetson Nano Developer Kit
- JetPack 4.6.6 (CUDA 10.2, TensorRT 8.2)
- USB Webcam
- 4GB+ RAM (recommended)

## Quick Start

### Development Setup

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/edge-ai-attendance.git
cd edge-ai-attendance
```

2. **Install dependencies**
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install package
pip install -e ".[dev]"
```

3. **Start PostgreSQL**
```bash
cd docker
docker-compose up -d postgres
```

4. **Run database migrations**
```bash
make db-init
```

5. **Start the API server**
```bash
make run-dev
```

6. **Start the frontend**
```bash
cd frontend
npm install
npm run dev
```

### Docker Deployment

1. **Build and run with Docker Compose**
```bash
cd docker
cp .env.example .env
# Edit .env with your settings

# Development mode (with frontend dev server)
docker-compose --profile dev up -d

# Production mode
docker-compose --profile prod up -d
```

2. **Access the application**
- Frontend: http://localhost (production) or http://localhost:5173 (dev)
- API: http://localhost:8000
- API Docs: http://localhost:8000/docs

### Jetson Nano Deployment

1. **Build TensorRT engines on Jetson**
```bash
# Transfer ONNX models to Jetson
scp models/*.onnx jetson@<jetson-ip>:/app/models/

# SSH into Jetson and build engines
ssh jetson@<jetson-ip>
cd /app/models

# Build RetinaFace engine
/usr/src/tensorrt/bin/trtexec \
    --onnx=retinaface.onnx \
    --saveEngine=retinaface.engine \
    --fp16

# Build ArcFace engine
/usr/src/tensorrt/bin/trtexec \
    --onnx=arcface.onnx \
    --saveEngine=arcface.engine \
    --fp16

# Build MiniFASNet engine
/usr/src/tensorrt/bin/trtexec \
    --onnx=minifasnet.onnx \
    --saveEngine=minifasnet.engine \
    --fp16
```

2. **Deploy with Docker**
```bash
cd docker
docker-compose -f docker-compose.jetson.yml up -d
```

## Project Structure

```
edge-ai-attendance/
├── src/
│   ├── models/
│   │   ├── face_detection/      # RetinaFace detector
│   │   ├── face_recognition/    # ArcFace recognizer
│   │   └── anti_spoofing/       # MiniFASNet
│   ├── inference/
│   │   ├── face_pipeline.py     # Full recognition pipeline
│   │   └── attendance_tracker.py
│   └── api/
│       ├── main.py              # FastAPI application
│       ├── routes/              # API endpoints
│       └── schemas/             # Pydantic models
├── database/
│   ├── models.py                # SQLAlchemy models
│   └── repository.py            # Data access layer
├── training/
│   ├── scripts/                 # Training scripts
│   └── notebooks/               # Jupyter notebooks
├── frontend/
│   └── src/
│       ├── pages/               # React pages
│       └── stores/              # Zustand stores
├── docker/
│   ├── Dockerfile.training
│   ├── Dockerfile.jetson
│   └── docker-compose.yml
└── models/                      # Model files (not in git)
```

## API Endpoints

### Recognition
- `POST /recognize` - Recognize faces in image
- `GET /ws/stream` - WebSocket for real-time recognition

### Enrollment
- `POST /enrollment/start` - Start enrollment session
- `POST /enrollment/capture` - Capture face for angle
- `POST /enrollment/finalize` - Complete enrollment

### Employees
- `GET /employees` - List all employees
- `POST /employees` - Create employee
- `GET /employees/{id}` - Get employee details
- `PUT /employees/{id}` - Update employee
- `DELETE /employees/{id}` - Delete employee

### Attendance
- `GET /attendance` - Get attendance records
- `GET /attendance/today` - Get today's records
- `GET /attendance/report` - Generate report

### Metrics
- `GET /health` - Health check
- `GET /metrics` - Performance metrics
- `GET /metrics/stats` - Dashboard statistics

## Model Performance

| Model | Input Size | Precision | Jetson FPS | Latency |
|-------|-----------|-----------|------------|---------|
| RetinaFace | 320x320 | FP16 | ~30 | ~33ms |
| ArcFace | 112x112 | FP16 | ~50 | ~20ms |
| MiniFASNet | 80x80 | FP16 | ~60 | ~17ms |
| **Full Pipeline** | - | FP16 | **15-20** | **~60ms** |

## Configuration

Environment variables (see `docker/.env.example`):

| Variable | Description | Default |
|----------|-------------|---------|
| `DATABASE_URL` | PostgreSQL connection string | - |
| `DETECTOR_PATH` | Path to RetinaFace engine | `/app/models/retinaface.engine` |
| `RECOGNIZER_PATH` | Path to ArcFace engine | `/app/models/arcface.engine` |
| `ANTISPOOFING_PATH` | Path to MiniFASNet engine | `/app/models/minifasnet.engine` |
| `SIMILARITY_THRESHOLD` | Face matching threshold | `0.4` |
| `LIVENESS_THRESHOLD` | Anti-spoofing threshold | `0.5` |

## Development

### Run tests
```bash
make test
```

### Format code
```bash
make format
```

### Lint code
```bash
make lint
```

### Export model to ONNX
```bash
make export-onnx
```

## Training Custom Models

See [training/README.md](training/README.md) for instructions on:
- Training RetinaFace on custom face datasets
- Fine-tuning ArcFace for your use case
- Training anti-spoofing models

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- [InsightFace](https://github.com/deepinsight/insightface) - Face detection and recognition models
- [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) - Anti-spoofing model
- [edge-ai-commons](https://github.com/yourusername/edge-ai-commons) - Shared utilities
