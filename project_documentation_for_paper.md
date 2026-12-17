# Smart Attendance System - Face Recognition
## Complete Project Documentation for Research Paper

---

## 1. Project Overview

The Smart Attendance System is a real-time attendance management system that uses face recognition technology to automatically record student/employee attendance. The system captures live video from a camera, detects and recognizes faces, compares them against a database of enrolled face embeddings, and logs attendance records with timestamps, confidence scores, and status (Present/Late).

The system is designed as a **desktop application** (no website required) with an optional REST API and web dashboard for extended deployment.

---

## 2. System Architecture

### High-Level Architecture

```
Smart Attendance System
├── Presentation Layer
│   ├── Desktop Application (OpenCV GUI window)
│   ├── REST API (FastAPI)
│   └── Web Dashboard (React + TypeScript + Vite) [Optional]
├── Application Layer
│   ├── Attendance Service (Real-time recognition loop)
│   ├── Camera Manager (Threaded video capture)
│   ├── Face Recognition Engine (1:N identification, 1:1 verification)
│   └── Embedding Extractor (FaceNet / ArcFace)
├── Data Access Layer
│   ├── SQLAlchemy ORM
│   ├── Repository Pattern (Person, Attendance, Session, Enrollment, Config)
│   └── SQLite Database
└── Infrastructure Layer
    ├── SQLite (primary database)
    ├── Docker / Docker Compose (deployment)
    └── CSV / Excel export (attendance logs)
```

### Data Flow

1. **Camera Capture**: `CameraManager` opens a webcam (default device 0) at 640×480, 30 FPS using OpenCV `cv2.VideoCapture`. Frames are captured in a background daemon thread to prevent UI blocking.
2. **Face Detection & Embedding Extraction**: Each frame is converted BGR→RGB and passed to `EmbeddingExtractor`, which uses either:
   - **FaceNet** (MTCNN detector + InceptionResnetV1 backbone), or
   - **ArcFace** (InsightFace `FaceAnalysis` with built-in detection + recognition).
3. **Similarity Matching**: The extracted 512-dimensional normalized embedding is compared against all enrolled prototypes using cosine similarity (dot product of normalized vectors).
4. **Identification Decision**: The best match across all enrolled persons (1:N) is selected. If similarity ≥ threshold, the person is recognized.
5. **Attendance Logging**: Recognized persons are recorded in SQLite (`attendance_records` table) and a CSV log with cooldown protection (default 5 seconds) to prevent duplicate entries.
6. **UI Feedback**: The desktop window displays recognition status (Recognized/Unknown), name, similarity score, and attendance confirmation.

---

## 3. Tools, Libraries, and Models Used

### Programming Language
- **Python 3.11.18**

### Core Libraries and Versions

| Category | Library | Version | Purpose |
|----------|---------|---------|---------|
| Deep Learning Framework | PyTorch | 2.2.2 | Neural network backend for FaceNet |
| Computer Vision | torchvision | 0.17.2 | Image transforms and utilities |
| Face Recognition Model | facenet-pytorch | 2.6.0 | FaceNet (InceptionResnetV1) + MTCNN |
| Face Recognition Model | insightface | 2.1 | ArcFace (buffalo_l, buffalo_s) |
| ONNX Runtime | onnxruntime | 1.32.0 | Model inference |
| Computer Vision / GUI | opencv-python | 4.11.0.86 | Camera access, image processing, display window |
| Image Processing | Pillow | 10.2.0 | Image I/O and conversion |
| Array Computing | NumPy | 1.26.4 | Embedding vector operations |
| Data Analysis | pandas | 2.0+ | CSV/Excel export, data manipulation |
| Machine Learning | scikit-learn | 1.3.0 | Evaluation metrics |
| Scientific Computing | scipy | 1.11.0 | Signal/math utilities |
| API Framework | FastAPI | 0.165.0 | REST API backend |
| ASGI Server | uvicorn[standard] | 0.23.0+ | API server |
| Data Validation | pydantic | 2.0+ | Request/response schemas |
| Database ORM | SQLAlchemy | 2.1.9 | Object-relational mapping |
| Database Engine | SQLite | built-in | File-based relational database |
| Database Migration | alembic | 1.11.0 | Schema migrations |
| Testing | pytest | 7.4.0 | Unit and integration tests |
| Async Testing | pytest-asyncio | 0.21.0 | Async test support |
| Code Formatting | black | 23.0.0 | Code style |
| Linting | ruff | 0.1.0 | Code linting |
| Type Checking | mypy | 1.5.0 | Static type analysis |

### Face Recognition Models (Supported)

| Model | Detector | Backbone | Embedding Dimension | Source |
|-------|----------|----------|---------------------|--------|
| FaceNet (VGGFace2) | MTCNN | InceptionResnetV1 | 512-dim | facenet-pytorch |
| FaceNet (CASIA-WebFace) | MTCNN | InceptionResnetV1 | 512-dim | facenet-pytorch |
| ArcFace (buffalo_l) | Built-in (InsightFace) | ArcFace ResNet | 512-dim | insightface |
| ArcFace (buffalo_s) | Built-in (InsightFace) | ArcFace ResNet | 512-dim | insightface |

### Face Detection for Visualization Only
- **Haar Cascade** (`cv2.data.haarcascades/haarcascade_frontalface_default.xml`) — used solely for drawing bounding boxes around detected faces in the desktop GUI. Not used for recognition.

### Technologies NOT Used in This Project
- dlib — not installed, not used
- YOLO — not installed, not used
- Flask — API uses FastAPI, not Flask
- Raspberry Pi — system runs on standard PC/laptop (CPU or CUDA)
- `face_recognition` library — not used; embeddings extracted directly via facenet-pytorch and insightface

---

## 4. Face Recognition Pipeline

### 4.1 Embedding Extraction

The `EmbeddingExtractor` class provides a unified interface for different models:

**FaceNet Path:**
1. Input image loaded via OpenCV or PIL
2. MTCNN detects and crops face to 160×160 pixels
3. `InceptionResnetV1` (pretrained on VGGFace2 or CASIA-WebFace) produces 512-dim embedding
4. Embedding is L2-normalized via `F.normalize`

**ArcFace Path:**
1. Input image converted RGB→BGR for InsightFace
2. `FaceAnalysis.get()` detects faces and extracts embeddings in one pass
3. Largest face selected by bounding box area
4. Returns `normed_embedding` (already L2-normalized, 512-dim)

### 4.2 Similarity Computation

Cosine similarity between normalized embeddings:

$$s(\mathbf{e}_p, \mathbf{e}_e) = \mathbf{e}_p \cdot \mathbf{e}_e$$

Since all embeddings are L2-normalized, cosine similarity equals the dot product.

### 4.3 Enrollment Process

Each person is enrolled by capturing multiple face images (default: 8 frames from camera) or by providing pre-computed embeddings:

1. For each image, an embedding is extracted
2. Embeddings are stored per person
3. A **prototype** is computed as the L2-normalized mean of all embeddings for that person:

$$\mathbf{p}_i = \frac{\frac{1}{N}\sum_{j=1}^{N} \mathbf{e}_{ij}}{\|\frac{1}{N}\sum_{j=1}^{N} \mathbf{e}_{ij}\|}$$

4. Enrollment data saved to JSON (`models/enrollments.json`) and SQLite (`enrollment_images` table)

### 4.4 Identification (1:N Matching)

Given a probe embedding $\mathbf{e}_p$:

1. Compute cosine similarity against all enrolled prototypes $\mathbf{p}_i$
2. Select the person with maximum similarity
3. If max similarity ≥ identification threshold (default: 0.65), return recognized result
4. Otherwise, return "unknown"

### 4.5 Verification (1:1 Matching)

Given a probe embedding and a specific person_id:

1. Retrieve the enrolled prototype for that person
2. Compute cosine similarity
3. If similarity ≥ verification threshold (default: 0.70), return verified

### 4.6 Attendance Logic

The `AttendanceService` runs a continuous loop:

1. Grab latest camera frame
2. Run `recognizer.identify(frame)` every `recognition_interval` seconds (default: 0.5s)
3. If recognized and cooldown elapsed (default: 5 seconds per person):
   - Determine status: PRESENT or LATE (based on session start time + `late_threshold_minutes`)
   - Insert record into `attendance_records` table with:
     - person_id, session_id, timestamp, status
     - confidence (similarity score), threshold_used
     - device_id, location
   - Append to CSV log (`data/attendance_log.csv`)
   - Emit event to callbacks (for WebSocket/UI updates)
4. Cooldown prevents duplicate entries for the same person within the time window

---

## 5. Database Schema (SQLite + SQLAlchemy)

### Tables

#### `persons`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| id | Integer | PK, Autoincrement | Internal record ID |
| person_id | String(64) | Unique, Index, Not Null | External person/student ID |
| name | String(128) | Not Null | Full name |
| email | String(256) | Nullable | Email address |
| department | String(128) | Nullable | Department/faculty |
| role | String(64) | Default "student" | Role: student, employee, teacher |
| is_active | Boolean | Default True | Soft delete flag |
| created_at | DateTime | Not Null | Record creation time |
| updated_at | DateTime | On update | Last modification time |

#### `attendance_records`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| id | Integer | PK, Autoincrement | Internal record ID |
| person_id | Integer | FK→persons.id, Index | Reference to person |
| session_id | String(64) | Not Null, Index | Attendance session ID |
| timestamp | DateTime | Not Null, Index | Attendance time |
| status | Enum | Default PRESENT | PRESENT, LATE, ABSENT, EXCUSED |
| confidence | Float | Nullable | Recognition similarity score |
| threshold_used | Float | Nullable | Threshold applied at recognition |
| device_id | String(64) | Nullable | Camera/device identifier |
| location | String(256) | Nullable | Room/location |
| notes | Text | Nullable | Additional notes |
| created_at | DateTime | Not Null | Record creation time |

#### `enrollment_images`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| id | Integer | PK, Autoincrement | Internal record ID |
| person_id | Integer | FK→persons.id, Index | Reference to person |
| image_path | String(512) | Not Null | Path to enrollment image |
| embedding | Text | Not Null | JSON array of embedding floats |
| model_type | String(32) | Not Null | Model used (vggface2, casia-webface, buffalo_l, etc.) |
| quality_score | Float | Nullable | Face quality score |
| is_primary | Boolean | Default False | Primary enrollment flag |
| created_at | DateTime | Not Null | Record creation time |

#### `attendance_sessions`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| id | Integer | PK, Autoincrement | Internal record ID |
| session_id | String(64) | Unique, Index, Not Null | Session identifier |
| name | String(256) | Not Null | Session name (e.g., "CS101 - Lecture 5") |
| description | Text | Nullable | Session description |
| start_time | DateTime | Not Null | Session start |
| end_time | DateTime | Nullable | Session end |
| location | String(256) | Nullable | Room/building |
| late_threshold_minutes | Integer | Default 15 | Minutes after start to count as late |
| is_active | Boolean | Default True | Session active flag |
| created_at | DateTime | Not Null | Record creation time |
| updated_at | DateTime | On update | Last modification |

#### `system_config`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| key | String(128) | PK | Configuration key |
| value | Text | Not Null | Configuration value |
| description | Text | Nullable | Description |
| updated_at | DateTime | On update | Last modification |

---

## 6. API Endpoints (FastAPI REST API)

### Person Management
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/persons` | Create a new person |
| GET | `/persons` | List all persons (with optional active filter) |
| GET | `/persons/{person_id}` | Get person details |
| PUT | `/persons/{person_id}` | Update person fields |
| DELETE | `/persons/{person_id}` | Deactivate person (soft delete) |
| POST | `/persons/{person_id}/enroll` | Enroll face images (multipart upload) |
| GET | `/persons/{person_id}/enrollments` | Get enrollment images for a person |

### Recognition
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/recognize` | Recognize face from base64-encoded image |
| POST | `/recognize/upload` | Recognize face from uploaded image file |

### Attendance
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/attendance/record` | Manually record attendance |
| GET | `/attendance/session/{session_id}` | Get attendance records for a session |
| GET | `/attendance/person/{person_id}` | Get attendance records for a person |
| GET | `/attendance/stats` | Get attendance statistics (total, present, late, absent, excused, rate) |
| GET | `/attendance/today/{session_id}` | Get today's attendance for a session |

### Sessions
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/sessions` | Create an attendance session |
| GET | `/sessions` | List all sessions |
| GET | `/sessions/current` | Get currently active session |
| GET | `/sessions/{session_id}` | Get session details |

### Service Control
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/service/start` | Start the attendance service |
| POST | `/service/stop` | Stop the attendance service |
| GET | `/service/status` | Get service running status |

### Camera
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/cameras` | List available camera devices |

### Configuration
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/config/{key}` | Get configuration value |
| PUT | `/config/{key}` | Set configuration value |

### Model Management
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/model/load` | Load/reload recognition model |
| GET | `/model/info` | Get current model information |

### WebSocket
| Method | Endpoint | Description |
|--------|----------|-------------|
| WS | `/ws` | Real-time recognition event streaming |

---

## 7. Desktop Application (GUI)

### File: `src/attendance/desktop_app.py`
Entry point: `scripts/run_desktop_attendance.py`

### Features
- **Live Camera View**: OpenCV window displays real-time camera feed (960×720 resizable)
- **Center Guidance Box**: A rectangular box (340×420 px) in the center instructs the user to place their face
- **Face Detection Visualization**: Haar Cascade draws green bounding boxes around detected faces (visual only, not used for recognition)
- **Real-Time Recognition**: Background thread runs recognition every 0.5 seconds
- **Status Display**: On-screen text shows:
  - "Recognizing..." during processing
  - "Recognized: [Name] (sim=0.XX)" in green when matched
  - "Unknown person" in red when not matched
  - "Attendance recorded: [Name]" confirmation
  - "ENROLLING - look at camera (X/8 frames)" during enrollment
- **Keyboard Controls**:
  - `q`: Quit application
  - `e`: Enroll a new person (prompts for name via terminal, captures 8 frames)
  - `r`: Reload enrollments from JSON
  - `s`: Save snapshot image to `data/snapshots/`
  - `x`: Export attendance to Excel (`.xlsx`)

### Configuration Options (CLI)
| Argument | Default | Description |
|----------|---------|-------------|
| `--image` | None | Path to single image for recognition (skip live camera) |
| `--model` | vggface2 | Model: vggface2, casia-webface, buffalo_l, buffalo_s |
| `--device` | cpu | Compute device: cpu or cuda |
| `--camera` | 0 | Camera device ID |
| `--threshold` | 0.65 | Identification threshold |
| `--session` | default | Attendance session name |
| `--db` | data/attendance.db | SQLite database path |
| `--enrollments` | models/enrollments.json | Enrollments JSON path |

---

## 8. Headless Mode (Terminal-Only)

### File: `scripts/run_headless_attendance.py`

For systems without a GUI/display (servers, SSH, headless Linux):

- Opens camera and runs recognition in terminal
- Prints recognition results to stdout with timestamps
- Records attendance to SQLite and CSV (`data/headless_attendance.csv`)
- Saves snapshots to `data/headless_snapshots/`
- 5-second cooldown per person
- Exit with `Ctrl+C`

---

## 9. Configuration

### Default Thresholds
| Parameter | Default | Description |
|-----------|---------|-------------|
| identification_threshold | 0.65 | Cosine similarity threshold for 1:N identification |
| verification_threshold | 0.70 | Cosine similarity threshold for 1:1 verification |
| min_recognition_interval | 2.0 seconds | Minimum seconds between recognition attempts for same person |
| cooldown_after_attendance | 5.0 seconds | Seconds to wait before recording attendance for same person again |
| recognition_interval | 0.5 seconds | Frame processing interval in recognition loop |
| enrollment target frames | 8 | Number of frames captured during enrollment |

### Camera Configuration
| Parameter | Default |
|-----------|---------|
| device_id | 0 |
| width | 640 |
| height | 480 |
| fps | 30 |
| buffer_size | 1 |

---

## 10. Model Performance (Benchmark Results)

The following results are from evaluation on the **LFW (Labeled Faces in the Wild) dataset** — a public benchmark dataset. These are **NOT** results from real student attendance experiments.

| Model | EER (%) | DIR @ EER (%) | DIR @ FAR ≤ 1% (%) |
|-------|---------|---------------|---------------------|
| VGGFace2 | 3.67 | 95.86 | 85.73 |
| CASIA-WebFace | 7.44 | 92.52 | 86.77 |

### Detailed VGGFace2 Operating Points

| Operating Point | Threshold | DIR (%) | FAR (%) | FRR (%) |
|-----------------|-----------|---------|---------|---------|
| EER point | 0.625 | 95.86 | 3.20 | 4.14 |
| FAR ≤ 1% point | 0.752 | 85.73 | 0.00 | 14.27 |

### Threshold Sweep Data
Available in `results/threshold_sweep.csv` — contains DIR, FAR, FRR values across thresholds from 0.0 to higher values.

---

## 11. Evaluation Results Files

| File | Description |
|------|-------------|
| `results/final_vggface2.csv` | Final evaluation results for VGGFace2 model |
| `results/final_facenet.csv` | Final evaluation results for FaceNet model |
| `results/final_casia-webface.csv` | Final evaluation results for CASIA-WebFace model |
| `results/roc_facenet.png` | ROC curve visualization |
| `results/threshold_sweep.csv` | DIR/FAR/FRR across threshold values |

---

## 12. Deployment Options

### 1. Desktop Application (Recommended for paper)
```
python scripts/run_desktop_attendance.py
```
- Opens camera in OpenCV window
- No web server required
- SQLite database + CSV logging
- Excel export capability

### 2. Headless Mode (No GUI)
```
python scripts/run_headless_attendance.py
```
- Terminal-only output
- Suitable for servers without display

### 3. REST API + Web Dashboard
```
python scripts/run_api.py          # Backend on port 8000
cd web && npm run dev              # Frontend on port 3000
```
- Full CRUD for persons, sessions, attendance
- Real-time WebSocket updates
- Image upload for enrollment/recognition

### 4. Docker Deployment
```
docker-compose up --build
```
- Backend container (port 8000)
- Frontend container (port 3000)
- Optional Redis cache
- Optional PostgreSQL (commented out)

---

## 13. Testing

### Unit Tests (`tests/`)
| File | Coverage |
|------|----------|
| `tests/test_core.py` | Embedding extraction, cosine similarity/distance, FaceRecognizer enrollment/identification/verification, EnrolledPerson prototype computation, threshold management |
| `tests/test_database.py` | PersonRepository CRUD, AttendanceRepository recording/queries, SessionRepository management, ConfigRepository key-value store |
| `tests/conftest.py` | Pytest fixtures for in-memory SQLite database |

### Test Commands
```bash
pytest tests/ -v
pytest tests/test_core.py -v
pytest tests/test_database.py -v
```

---

## 14. File Structure

```
smart-attendance/
├── CLAUDE.md                          # Project documentation (instructions)
├── README.md                          # Project overview and quick start
├── requirements.txt                   # Python dependencies
├── docker-compose.yml                 # Multi-container deployment
├── .env.example                       # Environment variables example
├── .gitignore                         # Git ignore rules
├── start_dev.sh                       # Development startup script
├── prepare_data.py                    # Data preparation script
├── overview.md                        # Alternative project overview
│
├── src/
│   ├── api/
│   │   ├── __init__.py
│   │   └── main.py                    # FastAPI REST API (all endpoints)
│   ├── core/
│   │   ├── __init__.py
│   │   ├── embeddings.py              # EmbeddingExtractor (FaceNet + ArcFace)
│   │   └── recognizer.py              # FaceRecognizer (enroll, identify, verify)
│   ├── attendance/
│   │   ├── __init__.py
│   │   ├── camera.py                  # CameraManager (threaded video capture)
│   │   ├── service.py                 # AttendanceService (real-time loop)
│   │   └── desktop_app.py             # DesktopAttendanceApp (OpenCV GUI)
│   ├── database/
│   │   ├── __init__.py
│   │   ├── models.py                  # SQLAlchemy models (5 tables)
│   │   ├── repository.py              # Repository pattern CRUD
│   │   └── session.py                 # Database session management
│   ├── evaluate.py                    # Model evaluation script
│   ├── evaluate_model.py              # Model evaluation
│   ├── evaluate_split.py              # Split evaluation
│   ├── extract.py                     # Embedding extraction
│   ├── extract_embeddings.py          # Batch embedding extraction
│   ├── test_arcface.py                # ArcFace testing
│   └── test_embedding.py              # Embedding testing
│
├── scripts/
│   ├── init_db.py                     # Initialize database with sample data
│   ├── enroll_from_data.py            # Enroll persons from data/enrolled/
│   ├── run_api.py                     # Run FastAPI server
│   ├── run_attendance.py              # Run attendance service (CLI)
│   ├── run_desktop_attendance.py      # Run desktop GUI application
│   └── run_headless_attendance.py     # Run headless/terminal attendance
│
├── data/
│   ├── attendance.db                  # SQLite database (runtime)
│   ├── attendance_log.csv             # Attendance CSV log
│   ├── headless_attendance.csv        # Headless mode CSV log
│   ├── enrollments.json               # Enrolled persons and embeddings (100 people from LFW)
│   ├── enrolled/                      # Enrollment images (LFW dataset samples)
│   ├── snapshots/                     # Camera snapshots
│   └── headless_snapshots/            # Headless mode snapshots
│   └── raw/lfw_home/                  # Raw LFW dataset files
│
├── embeddings_vggface2/               # Pre-computed FaceNet embeddings
│   ├── enrolled.npz
│   ├── test_known.npz
│   └── test_unknown.npz
│
├── embeddings_casia-webface/          # Pre-computed CASIA-WebFace embeddings
│   ├── enrolled.npz
│   ├── test_known.npz
│   └── test_unknown.npz
│
├── results/
│   ├── final_vggface2.csv             # VGGFace2 evaluation results
│   ├── final_facenet.csv              # FaceNet evaluation results
│   ├── final_casia-webface.csv        # CASIA-WebFace evaluation results
│   ├── roc_facenet.png                # ROC curve
│   └── threshold_sweep.csv            # Threshold sweep data
│
├── docker/
│   ├── Dockerfile.backend             # Backend container (Python 3.11-slim)
│   └── (Dockerfile.frontend, nginx.conf moved to backup)
│
├── tests/
│   ├── conftest.py
│   ├── test_core.py
│   └── test_database.py
│
└── venv/                              # Python virtual environment
```

---

## 15. Important Notes for Your Paper

### What is REAL (implemented and tested):
- Desktop application with OpenCV camera window
- Face recognition using FaceNet (VGGFace2, CASIA-WebFace) and ArcFace (buffalo_l, buffalo_s)
- SQLite database with 5 tables for persons, attendance, sessions, enrollment images, config
- FastAPI REST API with WebSocket support
- CSV and Excel export for attendance logs
- Unit tests with pytest
- Docker deployment configuration
- Benchmark results on LFW dataset (VGGFace2 EER=3.67%, CASIA-WebFace EER=7.44%)

### What is NOT yet implemented / NOT real results:
- **No real student testing.** The 100 enrolled people in `data/enrollments.json` are from the LFW public dataset (public figures), not actual students.
- **No lighting condition experiments** (normal, low light, backlight).
- **No speed/latency benchmarks** (FPS, recognition time per frame).
- **No accuracy/precision/recall on real attendance scenarios** with students.
- **No comparison between models on your own data** beyond LFW benchmark.

### Recommended Next Steps for Your Paper:
1. Use this documentation for the **Methodology** section.
2. Conduct experiments with real students (recommended N=30–50).
3. Test under multiple lighting conditions.
4. Measure FAR, FRR, EER, and recognition speed.
5. Fill in the results section with your actual experimental data.

---

## 16. How to Run the System

### Prerequisites
```bash
# Python 3.11+
# Camera (webcam)
# Display (for GUI version) - or use headless mode
```

### Quick Start (Desktop Application)
```bash
cd /media/mostafa/Study/My Projects/ML_Project
source venv/bin/activate
python scripts/run_desktop_attendance.py
```

### Quick Start (Headless)
```bash
source venv/bin/activate
python scripts/run_headless_attendance.py
```

### Quick Start (API)
```bash
source venv/bin/activate
python scripts/run_api.py
# API docs: http://localhost:8000/docs
```

---

*End of Project Documentation*