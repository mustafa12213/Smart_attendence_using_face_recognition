"""
Main Attendance Service - Real-time face recognition attendance.
"""
import logging
import threading
import time
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any, Callable
from dataclasses import dataclass, field
from pathlib import Path
import json

from ..core.recognizer import FaceRecognizer, ModelType, RecognitionResult
from ..database.session import get_session
from ..database.repository import PersonRepository, AttendanceRepository, SessionRepository, ConfigRepository
from ..database.models import AttendanceStatus
from .camera import CameraManager, CameraConfig

logger = logging.getLogger(__name__)


@dataclass
class AttendanceConfig:
    """Configuration for attendance service."""
    model_type: ModelType = ModelType.VGGFACE2
    device: str = "cpu"
    identification_threshold: float = 0.65
    verification_threshold: float = 0.70
    camera_config: CameraConfig = field(default_factory=CameraConfig)
    enrollment_dir: str = "data/enrolled"
    min_recognition_interval: float = 2.0  # Minimum seconds between recognitions for same person
    cooldown_after_attendance: float = 5.0  # Seconds to wait after recording attendance
    auto_create_persons: bool = False  # Auto-enroll unknown faces (for testing)
    session_id: Optional[str] = None


class AttendanceService:
    """
    Real-time attendance service with face recognition.

    Features:
    - Continuous camera capture
    - Face detection and recognition
    - Automatic attendance recording
    - Cooldown management to prevent duplicate entries
    - Configurable thresholds
    - Event callbacks for UI integration
    """

    def __init__(self, config: Optional[AttendanceConfig] = None):
        self.config = config or AttendanceConfig()
        self.recognizer = FaceRecognizer(
            model_type=self.config.model_type,
            device=self.config.device,
            identification_threshold=self.config.identification_threshold,
            verification_threshold=self.config.verification_threshold,
        )
        self.camera = CameraManager(self.config.camera_config)
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._last_recognition: Dict[str, float] = {}  # person_id -> last recognition time
        self._last_attendance: Dict[str, float] = {}  # person_id -> last attendance time
        self._current_session_id: Optional[str] = None
        self._callbacks: List[Callable[[Dict[str, Any]], None]] = []

    def add_callback(self, callback: Callable[[Dict[str, Any]], None]):
        """Add callback for recognition events."""
        self._callbacks.append(callback)

    def remove_callback(self, callback: Callable[[Dict[str, Any]], None]):
        """Remove callback."""
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    def _emit_event(self, event: Dict[str, Any]):
        """Emit event to all callbacks."""
        for callback in self._callbacks:
            try:
                callback(event)
            except Exception as e:
                logger.error(f"Callback error: {e}")

    def load_enrollments(self, enrollment_dir: Optional[str] = None) -> int:
        """Load enrolled persons from directory."""
        dir_path = Path(enrollment_dir or self.config.enrollment_dir)
        if not dir_path.exists():
            logger.warning(f"Enrollment directory not found: {dir_path}")
            return 0

        count = 0
        for person_dir in sorted(dir_path.iterdir()):
            if person_dir.is_dir():
                person_id = person_dir.name
                name = person_dir.name.replace("_", " ")
                images = []
                for ext in (".jpg", ".jpeg", ".png"):
                    images.extend(sorted(person_dir.glob(f"*{ext}")))

                if images:
                    success = self.recognizer.enroll(person_id, name, images)
                    if success > 0:
                        count += 1

        logger.info(f"Loaded {count} enrolled persons from {dir_path}")
        return count

    def load_enrollments_from_db(self) -> int:
        """Load enrolled persons from database."""
        with get_session() as session:
            persons = PersonRepository.get_all(session)
            count = 0
            for person in persons:
                # Load embeddings from database
                embeddings = []
                for model_type in [self.config.model_type.value]:
                    embs = AttendanceRepository.get_embeddings(session, person.person_id, model_type)
                    embeddings.extend(embs)

                if embeddings:
                    # Create person in recognizer
                    person_obj = self.recognizer.enrolled_people.get(person.person_id)
                    if not person_obj:
                        from ..core.recognizer import EnrolledPerson
                        person_obj = EnrolledPerson(person_id=person.person_id, name=person.name)
                        self.recognizer.enrolled_people[person.person_id] = person_obj
                        self.recognizer._person_id_to_name[person.person_id] = person.name

                    for emb in embeddings:
                        person_obj.add_embedding(np.array(emb, dtype=np.float32))
                    count += 1

            logger.info(f"Loaded {count} enrolled persons from database")
            return count

    def start_session(self, session_id: str) -> bool:
        """Start attendance session."""
        with get_session() as session:
            sess = SessionRepository.get_by_id(session, session_id)
            if not sess:
                logger.error(f"Session not found: {session_id}")
                return False
            if not sess.is_active:
                logger.error(f"Session not active: {session_id}")
                return False

        self._current_session_id = session_id
        logger.info(f"Started attendance session: {session_id}")
        return True

    def end_session(self):
        """End current attendance session."""
        if self._current_session_id:
            logger.info(f"Ended attendance session: {self._current_session_id}")
            self._current_session_id = None

    def start(self) -> bool:
        """Start the attendance service."""
        if self._running:
            logger.warning("Service already running")
            return True

        # Load enrollments
        self.load_enrollments()

        # Start camera
        if not self.camera.start():
            logger.error("Failed to start camera")
            return False

        # Set frame callback
        self.camera.set_frame_callback(self._process_frame)

        self._running = True
        self._thread = threading.Thread(target=self._service_loop, daemon=True)
        self._thread.start()

        logger.info("Attendance service started")
        return True

    def stop(self):
        """Stop the attendance service."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        self.camera.stop()
        logger.info("Attendance service stopped")

    def _service_loop(self):
        """Main service loop (runs in background thread)."""
        while self._running:
            # Periodic cleanup of old recognition times
            now = time.time()
            self._last_recognition = {
                k: v for k, v in self._last_recognition.items()
                if now - v < 60  # Keep last minute
            }
            self._last_attendance = {
                k: v for k, v in self._last_attendance.items()
                if now - v < 300  # Keep last 5 minutes
            }
            time.sleep(10)

    def _process_frame(self, frame):
        """Process a single frame for face recognition."""
        if not self._running or not self._current_session_id:
            return

        # Run recognition
        result = self.recognizer.identify(frame)

        event = {
            "type": "recognition",
            "timestamp": datetime.utcnow().isoformat(),
            "result": result.to_dict(),
            "session_id": self._current_session_id,
        }

        # Handle recognized person
        if result.is_recognized and result.person_id:
            person_id = result.person_id
            now = time.time()

            # Check recognition cooldown
            last_rec = self._last_recognition.get(person_id, 0)
            if now - last_rec >= self.config.min_recognition_interval:
                self._last_recognition[person_id] = now

                # Check attendance cooldown
                last_att = self._last_attendance.get(person_id, 0)
                if now - last_att >= self.config.cooldown_after_attendance:
                    # Record attendance
                    self._record_attendance(person_id, result)
                    self._last_attendance[person_id] = now
                    event["attendance_recorded"] = True

        self._emit_event(event)

    def _record_attendance(self, person_id: str, result: RecognitionResult):
        """Record attendance in database."""
        try:
            with get_session() as session:
                # Determine status based on session start time
                status = AttendanceStatus.PRESENT
                sess = SessionRepository.get_by_id(session, self._current_session_id)
                if sess and sess.start_time:
                    late_threshold = sess.start_time + timedelta(minutes=sess.late_threshold_minutes)
                    if datetime.utcnow() > late_threshold:
                        status = AttendanceStatus.LATE

                AttendanceRepository.record_attendance(
                    session=session,
                    person_id=person_id,
                    session_id=self._current_session_id,
                    status=status,
                    confidence=result.similarity,
                    threshold_used=result.threshold_used,
                    device_id=f"camera_{self.config.camera_config.device_id}",
                )

            logger.info(f"Attendance recorded: {result.person_name} ({person_id}) - {status.value}")
            self._emit_event({
                "type": "attendance_recorded",
                "timestamp": datetime.utcnow().isoformat(),
                "person_id": person_id,
                "person_name": result.person_name,
                "status": status.value,
                "confidence": result.similarity,
                "session_id": self._current_session_id,
            })
        except Exception as e:
            logger.error(f"Failed to record attendance: {e}")

    def get_status(self) -> Dict[str, Any]:
        """Get current service status."""
        return {
            "running": self._running,
            "camera_running": self.camera.is_running(),
            "enrolled_count": self.recognizer.num_enrolled,
            "current_session": self._current_session_id,
            "model_type": self.config.model_type.value,
            "thresholds": {
                "identification": self.config.identification_threshold,
                "verification": self.config.verification_threshold,
            },
        }

    def recognize_image(self, image) -> RecognitionResult:
        """Recognize a single image (for testing/manual use)."""
        return self.recognizer.identify(image)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


import numpy as np