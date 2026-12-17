# Smart Attendance System - Face Recognition

## Project Overview
Real-time attendance system using face recognition (FaceNet/ArcFace) with web dashboard, database, and deployment.

## Architecture
```
smart-attendance/
├── src/
│   ├── core/           # Face recognition engine
│   ├── database/       # SQLite models & operations
│   ├── api/            # FastAPI REST API
│   ├── attendance/     # Real-time attendance service
│   └── utils/          # Helpers
├── web/                # Frontend (React + Vite)
├── docker/             # Docker configs
├── tests/              # Unit & integration tests
├── scripts/            # Utility scripts
├── data/               # LFW dataset (existing)
├── embeddings_vggface2/  # Precomputed embeddings
├── embeddings_casia-webface/
└── results/            # Evaluation results
```

## Tech Stack
- **Face Recognition**: FaceNet (VGGFace2), ArcFace (InsightFace)
- **Database**: SQLite + SQLAlchemy
- **API**: FastAPI + Uvicorn
- **Frontend**: React + TypeScript + Vite + TailwindCSS
- **Real-time**: WebSockets (for live camera feed)
- **Deployment**: Docker + Docker Compose
- **Desktop** (optional): Tauri

## Current Status
- Data preparation (LFW dataset)
- Embedding extraction (VGGFace2, CASIA-WebFace)
- Evaluation (ROC, EER, DIR/FAR thresholds)
- Core recognition engine (refactor needed)
- Database models
- Real-time attendance service
- REST API
- Web Dashboard
- Docker deployment
- Desktop app

## Development Commands
```bash
# Setup
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Run API
uvicorn src.api.main:app --reload

# Run attendance service
python -m src.attendance.service

# Run frontend
cd web && npm run dev

# Docker
docker-compose up --build

# Tests
pytest tests/
```

## Model Performance (Current)
| Model | EER | DIR @ EER | DIR @ FAR≤1% |
|-------|-----|-----------|--------------|
| VGGFace2 | 3.67% | 95.86% | 85.73% |
| CASIA-WebFace | 7.44% | 92.52% | 86.77% |

## Next Steps Priority
1. Refactor core recognition engine (clean API)
2. Database schema & models
3. Real-time attendance service with camera
4. FastAPI REST API
5. Web Dashboard (React)
6. Docker Compose
6. ArcFace integration & comparison