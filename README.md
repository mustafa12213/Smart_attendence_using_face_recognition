# Smart Attendance System - Face Recognition

A complete real-time attendance system using face recognition (FaceNet/ArcFace) with web dashboard, REST API, and database.

## Features

- **Face Recognition**: FaceNet (VGGFace2, CASIA-WebFace) and ArcFace (InsightFace) models
- **Real-time Attendance**: Camera-based face detection and recognition with configurable thresholds
- **Web Dashboard**: React + TypeScript frontend with real-time updates via WebSocket
- **REST API**: FastAPI backend with full CRUD for persons, sessions, and attendance
- **Database**: SQLite with SQLAlchemy ORM (easily switchable to PostgreSQL)
- **Docker Support**: Multi-container deployment with docker-compose
- **Model Evaluation**: Built-in ROC, EER, DIR/FAR threshold analysis

## Architecture

```
smart-attendance/
├── src/
│   ├── core/           # Face recognition engine
│   │   ├── embeddings.py    # Embedding extraction (FaceNet, ArcFace)
│   │   └── recognizer.py    # Recognition logic (enroll, identify, verify)
│   ├── database/       # Database layer
│   │   ├── models.py        # SQLAlchemy models
│   │   ├── session.py       # Session management
│   │   └── repository.py    # CRUD operations
│   ├── api/            # FastAPI REST API
│   │   └── main.py          # API endpoints
│   ├── attendance/     # Real-time attendance service
│   │   ├── service.py       # Main attendance service
│   │   └── camera.py        # Camera management
│   └── utils/          # Utility functions
├── web/                # React frontend
│   ├── src/
│   │   ├── components/      # Reusable UI components
│   │   ├── pages/           # Page components
│   │   ├── services/        # API service
│   │   ├── hooks/           # Custom React hooks
│   │   └── types/           # TypeScript types
│   └── package.json
├── docker/             # Docker configurations
│   ├── Dockerfile.backend
│   ├── Dockerfile.frontend
│   └── nginx.conf
├── scripts/            # Utility scripts
│   ├── init_db.py           # Initialize database with sample data
│   ├── enroll_from_data.py  # Enroll persons from data/enrolled
│   ├── run_api.py           # Run FastAPI server
│   └── run_attendance.py    # Run attendance service
├── data/               # Dataset and enrollment images
├── embeddings_*/       # Pre-computed embeddings
├── results/            # Evaluation results
├── docker-compose.yml
├── requirements.txt
└── start_dev.sh        # Development startup script
```

## Quick Start

### Development Mode

```bash
# Make script executable and run
chmod +x start_dev.sh
./start_dev.sh
```

This will:
1. Create virtual environment
2. Install dependencies
3. Initialize database with sample data
4. Enroll persons from `data/enrolled/`
5. Start backend API on http://localhost:8000
6. Start frontend on http://localhost:3000

### Manual Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Initialize database
python scripts/init_db.py

# 4. Enroll persons (from LFW dataset in data/enrolled/)
python scripts/enroll_from_data.py --model vggface2

# 5. Start API server
python scripts/run_api.py

# 6. In another terminal, start frontend
cd web && npm install && npm run dev
```

### Docker Deployment

```bash
# Build and start all services
docker-compose up --build

# Access:
# Frontend: http://localhost:3000
# Backend API: http://localhost:8000
# API Docs: http://localhost:8000/docs
```

## Usage

### 1. Access the Dashboard
Open http://localhost:3000 to see the dashboard with attendance statistics.

### 2. Manage Persons
Go to "Persons" page to:
- Add new persons
- Enroll face images (drag & drop)
- Edit/deactivate persons

### 3. Create Sessions
Go to "Sessions" page to create attendance sessions with:
- Session ID, name, description
- Start/end time
- Location
- Late threshold

### 4. Start Live Attendance
Go to "Live Camera" page to:
- Configure model, device, threshold
- Select camera
- Start camera preview
- Start attendance service

### 5. View Attendance Records
Go to "Attendance" page to:
- Filter by session, person, status, date
- Export to CSV
- View confidence scores

## API Endpoints

### Persons
- `GET /persons` - List all persons
- `POST /persons` - Create person
- `GET /persons/{id}` - Get person
- `PUT /persons/{id}` - Update person
- `DELETE /persons/{id}` - Deactivate person
- `POST /persons/{id}/enroll` - Enroll face images

### Recognition
- `POST /recognize` - Recognize face (base64)
- `POST /recognize/upload` - Recognize face (file upload)

### Attendance
- `GET /attendance/session/{id}` - Get session attendance
- `GET /attendance/person/{id}` - Get person attendance
- `GET /attendance/stats` - Get statistics
- `GET /attendance/today/{id}` - Get today's attendance

### Sessions
- `GET /sessions` - List sessions
- `POST /sessions` - Create session
- `GET /sessions/current` - Get current session

### Service Control
- `POST /service/start` - Start attendance service
- `POST /service/stop` - Stop attendance service
- `GET /service/status` - Get service status

### WebSocket
- `WS /ws` - Real-time recognition events

## Model Performance

| Model | EER | DIR @ EER | DIR @ FAR≤1% |
|-------|-----|-----------|--------------|
| VGGFace2 | 3.67% | 95.86% | 85.73% |
| CASIA-WebFace | 7.44% | 92.52% | 86.77% |

## Configuration

Key settings in `.env`:
```env
DEFAULT_MODEL=vggface2
DEFAULT_DEVICE=cpu
IDENTIFICATION_THRESHOLD=0.65
VERIFICATION_THRESHOLD=0.70
MIN_RECOGNITION_INTERVAL=2.0
COOLDOWN_AFTER_ATTENDANCE=5.0
```

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific tests
pytest tests/test_core.py -v
pytest tests/test_database.py -v
```

## Project Structure Details

### Core Recognition (`src/core/`)
- `EmbeddingExtractor`: Unified interface for FaceNet and ArcFace
- `FaceRecognizer`: Main recognition engine with enrollment, identification, verification
- Supports multiple images per person with prototype-based matching
- Configurable thresholds for identification vs verification

### Database (`src/database/`)
- `Person`: Students/employees with metadata
- `AttendanceRecord`: Attendance entries with confidence, status
- `AttendanceSession`: Classes/meetings with scheduling
- `EnrollmentImage`: Stored enrollment images with embeddings
- `SystemConfig`: Key-value configuration store

### API (`src/api/`)
- Full REST API with Pydantic validation
- WebSocket for real-time updates
- File upload for enrollment/recognition
- CORS enabled for frontend integration

### Frontend (`web/`)
- React 18 + TypeScript + Vite
- TailwindCSS for styling
- Chart.js for analytics
- WebSocket for live updates
- Responsive design

### Attendance Service (`src/attendance/`)
- Threaded camera capture
- Real-time face recognition loop
- Cooldown management to prevent duplicate entries
- Event callbacks for UI integration

## License

MIT License - Feel free to use for educational and commercial purposes.