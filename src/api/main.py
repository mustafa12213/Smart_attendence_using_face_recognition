"""
FastAPI main application for Smart Attendance System.
"""
import logging
from contextlib import asynccontextmanager
from typing import List, Optional
from datetime import datetime, date, timedelta
from pathlib import Path
import base64
import io

from fastapi import FastAPI, Depends, HTTPException, Query, File, UploadFile, Form, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..core.recognizer import FaceRecognizer, ModelType, RecognitionResult
from ..core.embeddings import EmbeddingExtractor
from ..database.session import get_db, init_db
from ..database.repository import (
    PersonRepository,
    AttendanceRepository,
    EnrollmentRepository,
    SessionRepository,
    ConfigRepository,
)
from ..database.models import Person, AttendanceRecord, AttendanceSession, AttendanceStatus
from ..attendance.service import AttendanceService, AttendanceConfig
from ..attendance.camera import CameraManager, CameraConfig, list_cameras

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global service instance
attendance_service: Optional[AttendanceService] = None
recognizer: Optional[FaceRecognizer] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global recognizer
    # Initialize database
    import os
    db_path = os.getenv("DATABASE_URL", "sqlite:///data/attendance.db")
    init_db(db_path)
    # Initialize recognizer
    recognizer = FaceRecognizer(model_type=ModelType.VGGFACE2)
    yield
    # Cleanup
    if attendance_service:
        attendance_service.stop()


app = FastAPI(
    title="Smart Attendance API",
    description="Real-time face recognition attendance system",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== Pydantic Models ====================

class PersonCreate(BaseModel):
    person_id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=128)
    email: Optional[str] = None
    department: Optional[str] = None
    role: str = "student"


class PersonUpdate(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None
    department: Optional[str] = None
    role: Optional[str] = None
    is_active: Optional[bool] = None


class PersonResponse(BaseModel):
    id: int
    person_id: str
    name: str
    email: Optional[str]
    department: Optional[str]
    role: str
    is_active: bool
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class AttendanceRecordResponse(BaseModel):
    id: int
    person_id: str
    person_name: str
    session_id: str
    timestamp: datetime
    status: str
    confidence: Optional[float]
    threshold_used: Optional[float]
    device_id: Optional[str]
    location: Optional[str]

    class Config:
        from_attributes = True


class SessionCreate(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=256)
    description: Optional[str] = None
    start_time: datetime
    end_time: Optional[datetime] = None
    location: Optional[str] = None
    late_threshold_minutes: int = 15


class SessionResponse(BaseModel):
    id: int
    session_id: str
    name: str
    description: Optional[str]
    start_time: datetime
    end_time: Optional[datetime]
    location: Optional[str]
    late_threshold_minutes: int
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True


class RecognitionRequest(BaseModel):
    image_base64: str
    threshold: Optional[float] = None


class RecognitionResponse(BaseModel):
    person_id: Optional[str]
    person_name: Optional[str]
    similarity: float
    is_recognized: bool
    is_unknown: bool
    threshold_used: float


class AttendanceStats(BaseModel):
    total: int
    present: int
    late: int
    absent: int
    excused: int
    attendance_rate: float


class CameraInfo(BaseModel):
    id: int
    width: int
    height: int
    fps: float


class ConfigItem(BaseModel):
    key: str
    value: str
    description: Optional[str] = None


# ==================== WebSocket Manager ====================

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                pass


manager = ConnectionManager()


# ==================== API Endpoints ====================

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


# --- Person Management ---

@app.post("/persons", response_model=PersonResponse, status_code=201)
async def create_person(person: PersonCreate, db: Session = Depends(get_db)):
    """Create a new person."""
    # Check if person_id already exists
    existing = PersonRepository.get_by_id(db, person.person_id)
    if existing:
        raise HTTPException(status_code=400, detail="Person ID already exists")

    db_person = PersonRepository.create(
        db,
        person_id=person.person_id,
        name=person.name,
        email=person.email,
        department=person.department,
        role=person.role,
    )
    return db_person


@app.get("/persons", response_model=List[PersonResponse])
async def list_persons(
    active_only: bool = True,
    db: Session = Depends(get_db),
):
    """List all persons."""
    persons = PersonRepository.get_all(db, active_only=active_only)
    return persons


@app.get("/persons/{person_id}", response_model=PersonResponse)
async def get_person(person_id: str, db: Session = Depends(get_db)):
    """Get person by ID."""
    person = PersonRepository.get_by_id(db, person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    return person


@app.put("/persons/{person_id}", response_model=PersonResponse)
async def update_person(person_id: str, update: PersonUpdate, db: Session = Depends(get_db)):
    """Update person."""
    person = PersonRepository.update(db, person_id, **update.model_dump(exclude_unset=True))
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    return person


@app.delete("/persons/{person_id}")
async def delete_person(person_id: str, db: Session = Depends(get_db)):
    """Delete (deactivate) person."""
    success = PersonRepository.delete(db, person_id)
    if not success:
        raise HTTPException(status_code=404, detail="Person not found")
    return {"message": "Person deactivated"}


# --- Enrollment ---

@app.post("/persons/{person_id}/enroll")
async def enroll_person(
    person_id: str,
    images: List[UploadFile] = File(...),
    model_type: str = Form("vggface2"),
    db: Session = Depends(get_db),
):
    """Enroll person with multiple images."""
    person = PersonRepository.get_by_id(db, person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")

    # Validate model type
    try:
        model_enum = ModelType(model_type)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid model type: {model_type}")

    extractor = EmbeddingExtractor(model_type=model_enum)
    enrolled_count = 0
    embeddings = []

    for image_file in images:
        contents = await image_file.read()
        # Convert to PIL Image
        from PIL import Image
        img = Image.open(io.BytesIO(contents))

        emb = extractor.extract(img)
        if emb is not None:
            embeddings.append(emb.tolist())
            # Save to database
            import json
            EnrollmentRepository.add_image(
                db,
                person_id,
                f"uploads/{person_id}/{image_file.filename}",
                emb.tolist(),
                model_type,
            )
            enrolled_count += 1

    # Also enroll in recognizer if running
    global recognizer
    if recognizer and embeddings:
        import numpy as np
        for emb in embeddings:
            recognizer.enroll(person_id, person.name, [np.array(emb)])

    return {
        "person_id": person_id,
        "enrolled_images": enrolled_count,
        "total_images": len(images),
        "embeddings_count": len(embeddings),
    }


@app.get("/persons/{person_id}/enrollments")
async def get_enrollments(person_id: str, db: Session = Depends(get_db)):
    """Get enrollment images for a person."""
    person = PersonRepository.get_by_id(db, person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")

    images = EnrollmentRepository.get_all_for_person(db, person_id)
    return [
        {
            "id": img.id,
            "image_path": img.image_path,
            "model_type": img.model_type,
            "quality_score": img.quality_score,
            "is_primary": img.is_primary,
            "created_at": img.created_at,
        }
        for img in images
    ]


# --- Recognition ---

@app.post("/recognize", response_model=RecognitionResponse)
async def recognize_face(request: RecognitionRequest):
    """Recognize face from base64 image."""
    global recognizer
    if not recognizer:
        raise HTTPException(status_code=503, detail="Recognizer not initialized")

    # Decode base64 image
    try:
        image_data = base64.b64decode(request.image_base64)
        from PIL import Image
        img = Image.open(io.BytesIO(image_data))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image data: {e}")

    result = recognizer.identify(img, threshold=request.threshold)
    return RecognitionResponse(**result.to_dict())


@app.post("/recognize/upload", response_model=RecognitionResponse)
async def recognize_upload(file: UploadFile = File(...), threshold: Optional[float] = None):
    """Recognize face from uploaded image."""
    global recognizer
    if not recognizer:
        raise HTTPException(status_code=503, detail="Recognizer not initialized")

    contents = await file.read()
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    result = recognizer.identify(img, threshold=threshold)
    return RecognitionResponse(**result.to_dict())


# --- Attendance ---

@app.post("/attendance/record")
async def record_attendance(
    person_id: str,
    session_id: str,
    confidence: float,
    threshold_used: float,
    device_id: Optional[str] = None,
    location: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """Manually record attendance."""
    record = AttendanceRepository.record_attendance(
        db,
        person_id=person_id,
        session_id=session_id,
        status=AttendanceStatus.PRESENT,
        confidence=confidence,
        threshold_used=threshold_used,
        device_id=device_id,
        location=location,
    )
    return {"id": record.id, "message": "Attendance recorded"}


@app.get("/attendance/session/{session_id}", response_model=List[AttendanceRecordResponse])
async def get_session_attendance(session_id: str, db: Session = Depends(get_db)):
    """Get attendance records for a session."""
    records = AttendanceRepository.get_by_session(db, session_id)
    return [
        AttendanceRecordResponse(
            id=r.id,
            person_id=r.person.person_id,
            person_name=r.person.name,
            session_id=r.session_id,
            timestamp=r.timestamp,
            status=r.status.value,
            confidence=r.confidence,
            threshold_used=r.threshold_used,
            device_id=r.device_id,
            location=r.location,
        )
        for r in records
    ]


@app.get("/attendance/person/{person_id}", response_model=List[AttendanceRecordResponse])
async def get_person_attendance(person_id: str, limit: int = 100, db: Session = Depends(get_db)):
    """Get attendance records for a person."""
    records = AttendanceRepository.get_by_person(db, person_id, limit=limit)
    return [
        AttendanceRecordResponse(
            id=r.id,
            person_id=r.person.person_id,
            person_name=r.person.name,
            session_id=r.session_id,
            timestamp=r.timestamp,
            status=r.status.value,
            confidence=r.confidence,
            threshold_used=r.threshold_used,
            device_id=r.device_id,
            location=r.location,
        )
        for r in records
    ]


@app.get("/attendance/stats", response_model=AttendanceStats)
async def get_attendance_stats(
    person_id: Optional[str] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    db: Session = Depends(get_db),
):
    """Get attendance statistics."""
    stats = AttendanceRepository.get_statistics(db, person_id, start_date, end_date)
    return AttendanceStats(**stats)


@app.get("/attendance/today/{session_id}")
async def get_today_attendance(session_id: str, db: Session = Depends(get_db)):
    """Get today's attendance for a session."""
    return AttendanceRepository.get_today_attendance(db, session_id)


# --- Sessions ---

@app.post("/sessions", response_model=SessionResponse, status_code=201)
async def create_session(session: SessionCreate, db: Session = Depends(get_db)):
    """Create attendance session."""
    existing = SessionRepository.get_by_id(db, session.session_id)
    if existing:
        raise HTTPException(status_code=400, detail="Session ID already exists")

    db_session = SessionRepository.create(
        db,
        session_id=session.session_id,
        name=session.name,
        start_time=session.start_time,
        end_time=session.end_time,
        location=session.location,
        description=session.description,
        late_threshold_minutes=session.late_threshold_minutes,
    )
    return db_session


@app.get("/sessions", response_model=List[SessionResponse])
async def list_sessions(active_only: bool = False, db: Session = Depends(get_db)):
    """List attendance sessions."""
    if active_only:
        sessions = SessionRepository.get_active(db)
    else:
        sessions = db.query(AttendanceSession).order_by(desc(AttendanceSession.start_time)).all()
    return sessions


@app.get("/sessions/current", response_model=Optional[SessionResponse])
async def get_current_session(db: Session = Depends(get_db)):
    """Get currently active session."""
    session = SessionRepository.get_current(db)
    return session


@app.get("/sessions/{session_id}", response_model=SessionResponse)
async def get_session(session_id: str, db: Session = Depends(get_db)):
    """Get session by ID."""
    session = SessionRepository.get_by_id(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


# --- Camera ---

@app.get("/cameras", response_model=List[CameraInfo])
async def list_available_cameras():
    """List available cameras."""
    cameras = list_cameras()
    return cameras


# --- Attendance Service Control ---

@app.post("/service/start")
async def start_service(
    session_id: Optional[str] = None,
    model_type: str = "vggface2",
    device: str = "cpu",
    camera_id: int = 0,
    identification_threshold: float = 0.65,
):
    """Start attendance service."""
    global attendance_service

    if attendance_service and attendance_service._running:
        return {"status": "already_running"}

    try:
        model_enum = ModelType(model_type)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid model type: {model_type}")

    config = AttendanceConfig(
        model_type=model_enum,
        device=device,
        identification_threshold=identification_threshold,
        camera_config=CameraConfig(device_id=camera_id),
    )

    attendance_service = AttendanceService(config)

    # Add WebSocket broadcast callback
    attendance_service.add_callback(lambda event: manager.broadcast(event))

    if session_id:
        attendance_service.start_session(session_id)

    success = attendance_service.start()
    if not success:
        raise HTTPException(status_code=500, detail="Failed to start service")

    return {"status": "started", "session_id": session_id}


@app.post("/service/stop")
async def stop_service():
    """Stop attendance service."""
    global attendance_service
    if attendance_service:
        attendance_service.stop()
        attendance_service = None
    return {"status": "stopped"}


@app.get("/service/status")
async def service_status():
    """Get attendance service status."""
    global attendance_service
    if attendance_service:
        return attendance_service.get_status()
    return {"running": False}


# --- WebSocket for real-time updates ---

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket for real-time attendance events."""
    await manager.connect(websocket)
    try:
        while True:
            # Keep connection alive
            data = await websocket.receive_text()
            # Echo back for ping/pong
            await websocket.send_text(data)
    except WebSocketDisconnect:
        manager.disconnect(websocket)


# --- Configuration ---

@app.get("/config/{key}")
async def get_config(key: str, db: Session = Depends(get_db)):
    """Get configuration value."""
    value = ConfigRepository.get(db, key)
    if value is None:
        raise HTTPException(status_code=404, detail="Config not found")
    return {"key": key, "value": value}


@app.put("/config/{key}")
async def set_config(key: str, config: ConfigItem, db: Session = Depends(get_db)):
    """Set configuration value."""
    ConfigRepository.set(db, key, config.value, config.description)
    return {"key": key, "value": config.value}


# --- Model Management ---

@app.post("/model/load")
async def load_model(model_type: str = "vggface2", device: str = "cpu"):
    """Load/reload recognition model."""
    global recognizer
    try:
        model_enum = ModelType(model_type)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid model type: {model_type}")

    recognizer = FaceRecognizer(model_type=model_enum, device=device)
    return {"model_type": model_type, "device": device, "status": "loaded"}


@app.get("/model/info")
async def model_info():
    """Get current model info."""
    global recognizer
    if recognizer:
        return {
            "model_type": recognizer.extractor.model_type.value,
            "device": recognizer.extractor.device,
            "embedding_dim": recognizer.extractor.embedding_dim,
            "enrolled_count": recognizer.num_enrolled,
            "thresholds": {
                "identification": recognizer.identification_threshold,
                "verification": recognizer.verification_threshold,
            },
        }
    return {"status": "not_loaded"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)