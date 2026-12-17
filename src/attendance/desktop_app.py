"""
Desktop Smart Attendance Application.
=====================================

Pure desktop app (no website). Opens the camera, shows the feed in an
OpenCV window, recognizes faces and records attendance.

Workflow:
    1. Camera opens in a window.
    2. Put your face in the center box -> the system recognizes you
       (1:N match against enrolled embeddings) and draws name + similarity.
    3. When recognized, attendance is recorded in SQLite + CSV log
       (with a cooldown so the same person isn't recorded twice in a row).
    4. Press 'e' to enroll a new person (captures several frames from the
       camera, extracts embeddings and saves them).
    5. Press 'q' to quit.

Usage:
    python scripts/run_desktop_attendance.py            # live camera
    python scripts/run_desktop_attendance.py --image photo.jpg   # recognize one photo
    python scripts/run_desktop_attendance.py --model buffalo_l --device cpu
"""

from __future__ import annotations

import csv
import json
import logging
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..core.recognizer import FaceRecognizer, ModelType, RecognitionResult
from ..core.embeddings import EmbeddingExtractor
from ..attendance.camera import CameraManager, CameraConfig
from ..database.session import init_db, get_session
from ..database.repository import (
    PersonRepository,
    AttendanceRepository,
    SessionRepository,
)
from ..database.models import AttendanceStatus

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENROLLMENTS = PROJECT_ROOT / "models" / "enrollments.json"
DATA_ENROLLMENTS = PROJECT_ROOT / "data" / "enrollments.json"
DEFAULT_DB = PROJECT_ROOT / "data" / "attendance.db"
ATTENDANCE_CSV = PROJECT_ROOT / "data" / "attendance_log.csv"
SNAPSHOT_DIR = PROJECT_ROOT / "data" / "snapshots"


# --------------------------------------------------------------------------- #
# UI text (ASCII only so cv2.putText renders reliably on all platforms)
# --------------------------------------------------------------------------- #
UI = {
    "title": "Smart Attendance - Face Recognition",
    "place_face": "Place your face in the box",
    "recognizing": "Recognizing...",
    "recognized": "Recognized: {}",
    "unknown": "Unknown person",
    "attendance": "Attendance recorded: {}",
    "already": "Already recorded recently (cooldown)",
    "enrolling": "ENROLLING - look at camera ({}/{} frames)",
    "enroll_done": "Enrolled '{}' successfully",
    "enroll_fail": "Enrollment failed - no face detected",
    "no_enrollments": "No enrolled people. Press 'e' to enroll someone.",
    "instructions": "q=quit  e=enroll new person  r=reload  s=snapshot",
    "image_mode": "IMAGE MODE - {}",
}


class DesktopAttendanceApp:
    """Desktop attendance application with live camera recognition."""

    def __init__(
        self,
        model_type: str = "vggface2",
        device: str = "cpu",
        camera_id: int = 0,
        threshold: float = 0.65,
        enrollments_path: Path | str = DEFAULT_ENROLLMENTS,
        db_path: Path | str = DEFAULT_DB,
        session_name: str = "default",
        cooldown: float = 5.0,
        recognition_interval: float = 0.5,
    ):
        self.model_type = ModelType(model_type)
        self.device = device
        self.camera_id = camera_id
        self.threshold = threshold
        self.enrollments_path = Path(enrollments_path)
        self.db_path = Path(db_path)
        self.cooldown = cooldown
        self.recognition_interval = recognition_interval

        # --- face recognition engine ------------------------------------- #
        self.recognizer = FaceRecognizer(
            model_type=self.model_type,
            device=self.device,
            identification_threshold=self.threshold,
        )
        self.extractor: EmbeddingExtractor = self.recognizer.extractor

        # --- camera ------------------------------------------------------- #
        self.camera = CameraManager(CameraConfig(device_id=camera_id))

        # --- database ----------------------------------------------------- #
        init_db(f"sqlite:///{self.db_path}")
        self.session_id = self._ensure_session(session_name)

        # --- enrollment data ---------------------------------------------- #
        self.enrolled_names: dict[str, str] = {}
        self._load_enrollments()

        # --- attendance state --------------------------------------------- #
        self._last_attendance: dict[str, float] = {}
        self._last_recorded: Optional[tuple[str, float, str]] = None  # name, sim, time

        # --- threading state ---------------------------------------------- #
        self._running = False
        self._recognition_running = False
        self._recogn_thread: Optional[threading.Thread] = None
        self._result_lock = threading.Lock()
        self._latest_result: Optional[RecognitionResult] = None
        self._latest_frame: Optional[np.ndarray] = None

        # --- face boxes (Haar, fast, just for drawing) -------------------- #
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._face_cascade = cv2.CascadeClassifier(cascade_path)
        self._has_cascade = not self._face_cascade.empty()

        # --- UI state ----------------------------------------------------- #
        self._enrolling = False
        self._enroll_name = ""
        self._enroll_embeddings: list[np.ndarray] = []
        self._enroll_frame_count = 0
        self._enroll_target = 8

        ATTENDANCE_CSV.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        if not ATTENDANCE_CSV.exists():
            with open(ATTENDANCE_CSV, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["timestamp", "person_id", "name", "similarity", "status", "session"]
                )

    # ------------------------------------------------------------------ #
    # Database helpers
    # ------------------------------------------------------------------ #
    def _ensure_session(self, session_name: str) -> str:
        with get_session() as session:
            sess = SessionRepository.get_current(session)
            if sess is None:
                sess = SessionRepository.create(
                    session=session,
                    session_id=f"desktop_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}",
                    name=session_name,
                    start_time=datetime.utcnow(),
                    location="desktop_camera",
                )
            return sess.session_id

    def _ensure_person_in_db(self, person_id: str, name: str) -> None:
        with get_session() as session:
            if PersonRepository.get_by_id(session, person_id) is None:
                PersonRepository.create(
                    session=session, person_id=person_id, name=name
                )

    def _record_attendance(self, result: RecognitionResult) -> None:
        if not result.is_recognized or not result.person_id:
            return
        person_id = result.person_id
        now = time.time()
        if now - self._last_attendance.get(person_id, 0) < self.cooldown:
            return

        with get_session() as session:
            person = PersonRepository.get_by_id(session, person_id)
            if person is None:
                person = PersonRepository.create(
                    session=session, person_id=person_id, name=result.person_name or person_id
                )
            AttendanceRepository.record_attendance(
                session=session,
                person_id=person_id,
                session_id=self.session_id,
                status=AttendanceStatus.PRESENT,
                confidence=result.similarity,
                threshold_used=result.threshold_used,
                device_id=f"camera_{self.camera_id}",
                location="desktop_camera",
            )
        self._last_attendance[person_id] = now

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(ATTENDANCE_CSV, "a", newline="") as f:
            csv.writer(f).writerow(
                [ts, person_id, result.person_name, round(result.similarity, 4),
                 "PRESENT", self.session_id]
            )
        self._last_recorded = (result.person_name or person_id, result.similarity, ts)
        logger.info(
            "Attendance recorded: %s (%s) sim=%.3f",
            result.person_name, person_id, result.similarity,
        )

    # ------------------------------------------------------------------ #
    # Enrollment persistence
    # ------------------------------------------------------------------ #
    def _load_enrollments(self) -> int:
        """Load enrollments from JSON into the recognizer + ensure DB rows."""
        path = self.enrollments_path if self.enrollments_path.exists() else DATA_ENROLLMENTS
        if not path.exists():
            logger.warning("No enrollments file found at %s or %s",
                           self.enrollments_path, DATA_ENROLLMENTS)
            return 0
        n = self.recognizer.load(path)
        with get_session() as session:
            for entry in self.recognizer.get_enrolled_list():
                self._ensure_person_in_db(entry["person_id"], entry["name"])
                self.enrolled_names[entry["person_id"]] = entry["name"]
        logger.info("Loaded %d enrolled people from %s", n, path)
        return n

    def _save_enrollments(self) -> None:
        self.enrollments_path.parent.mkdir(parents=True, exist_ok=True)
        self.recognizer.save(self.enrollments_path)

    # ------------------------------------------------------------------ #
    # Recognition loop (background thread)
    # ------------------------------------------------------------------ #
    def _recognition_loop(self) -> None:
        while self._recognition_running:
            frame = self.camera.get_frame()
            if frame is None:
                time.sleep(0.02)
                continue

            if self._enrolling:
                time.sleep(0.05)
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = self.recognizer.identify(rgb)
            with self._result_lock:
                self._latest_result = result

            if result.is_recognized:
                self._record_attendance(result)

            time.sleep(self.recognition_interval)

    # ------------------------------------------------------------------ #
    # Enrollment (captures frames from the live camera)
    # ------------------------------------------------------------------ #
    def _start_enrollment(self, name: str) -> None:
        self._enrolling = True
        self._enroll_name = name
        self._enroll_embeddings = []
        self._enroll_frame_count = 0
        logger.info("Starting enrollment for %s", name)

    def _finish_enrollment(self) -> bool:
        """Called when enough frames captured. Returns True on success."""
        if not self._enroll_embeddings:
            logger.warning(self._t("enroll_fail"))
            self._enrolling = False
            self._enroll_name = ""
            return False

        # person_id: slug from name + timestamp (unique)
        person_id = (
            "".join(ch if ch.isalnum() else "_" for ch in self._enroll_name.strip())
            or "person"
        )
        person_id = f"{person_id}_{int(time.time())}"

        self.recognizer.enroll(
            person_id=person_id,
            name=self._enroll_name,
            embeddings=self._enroll_embeddings,
        )
        self._save_enrollments()
        self._ensure_person_in_db(person_id, self._enroll_name)
        self.enrolled_names[person_id] = self._enroll_name
        logger.info(self._t("enroll_done").format(self._enroll_name))
        self._enrolling = False
        self._enroll_name = ""
        return True

    def _capture_enrollment_frame(self, frame: np.ndarray) -> None:
        """Extract one embedding from the current frame during enrollment."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        emb = self.extractor.extract(rgb)
        if emb is not None:
            self._enroll_embeddings.append(emb)
            self._enroll_frame_count += 1
            if self._enroll_frame_count >= self._enroll_target:
                self._finish_enrollment()

    # ------------------------------------------------------------------ #
    # UI drawing
    # ------------------------------------------------------------------ #
    @staticmethod
    def _t(key: str, *args) -> str:
        return UI[key].format(*args) if args else UI[key]

    def _draw(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        show = frame.copy()

        # Face boxes (for visual only)
        if self._has_cascade:
            gray = cv2.cvtColor(show, cv2.COLOR_BGR2GRAY)
            faces = self._face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(90, 90)
            )
            for (x, y, fw, fh) in faces:
                cv2.rectangle(show, (x, y), (x + fw, y + fh), (0, 255, 0), 2)
                cv2.putText(show, "face", (x, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Center guidance box
        box_w, box_h = 340, 420
        x0, y0 = (w - box_w) // 2, (h - box_h) // 2
        color = (0, 200, 0) if (self._latest_result and self._latest_result.is_recognized) else (60, 60, 60)
        cv2.rectangle(show, (x0, y0), (x0 + box_w, y0 + box_h), color, 3)
        cv2.putText(show, self._t("place_face"), (x0 + 10, y0 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Status banner
        with self._result_lock:
            result = self._latest_result

        banner_y = 40
        if self._enrolling:
            txt = self._t("enrolling", self._enroll_frame_count, self._enroll_target)
            cv2.putText(show, txt, (10, banner_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 165, 255), 2)
        elif result is None:
            cv2.putText(show, self._t("recognizing"), (10, banner_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 0), 2)
        elif result.is_recognized and result.person_id:
            name = self.enrolled_names.get(result.person_id, result.person_name or result.person_id)
            txt = self._t("recognized", f"{name}  ({result.similarity:.2f})")
            cv2.putText(show, txt, (10, banner_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            if self._last_recorded and self._last_recorded[0] == name:
                att_txt = self._t("attendance", name)
                cv2.putText(show, att_txt, (10, banner_y + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        else:
            cv2.putText(show, self._t("unknown"), (10, banner_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

        # Model / session info
        cv2.putText(
            show,
            f"model={self.model_type.value}  thr={self.threshold:.2f}  session={self.session_id[:12]}",
            (10, h - 50),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1,
        )
        cv2.putText(show, self._t("instructions"), (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

        return show

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def run(self) -> int:
        if not self.camera.start():
            logger.error("Failed to open camera %d", self.camera_id)
            return 1

        self._running = True
        self._recognition_running = True
        self._recogn_thread = threading.Thread(target=self._recognition_loop, daemon=True)
        self._recogn_thread.start()

        window_name = self._t("title")
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 960, 720)

        logger.info("Desktop attendance started. Press 'q' to quit.")
        try:
            while self._running:
                frame = self.camera.get_frame()
                if frame is None:
                    time.sleep(0.01)
                    continue

                # Enrollment capture from live frames
                if self._enrolling:
                    self._capture_enrollment_frame(frame)

                show = self._draw(frame)
                cv2.imshow(window_name, show)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("e") and not self._enrolling:
                    name = input("\nEnter name for new person: ").strip()
                    if name:
                        self._start_enrollment(name)
                    else:
                        print("Empty name, enrolment cancelled.")
                elif key == ord("r"):
                    self._load_enrollments()
                    print("Enrollments reloaded.")
                elif key == ord("s"):
                    snap = SNAPSHOT_DIR / f"snap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(snap), frame)
                    print("Snapshot saved:", snap)
                # Window closed by user
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.stop()
        return 0

    def recognize_image(self, image_path: Path | str) -> RecognitionResult:
        """Recognize a single image file and show it in a window."""
        image_path = Path(image_path)
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = self.recognizer.identify(rgb)
        logger.info("Image %s -> %s sim=%.3f", image_path.name,
                    result.person_name or "unknown", result.similarity)

        show = img.copy()
        h, w = show.shape[:2]
        if result.is_recognized:
            name = self.enrolled_names.get(result.person_id, result.person_name or result.person_id)
            txt = f"Recognized: {name}  ({result.similarity:.2f})"
            color = (0, 255, 0)
        else:
            txt = "Unknown person"
            color = (0, 0, 255)
        cv2.putText(show, txt, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.putText(show, self._t("image_mode").format(image_path.name), (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

        window_name = "Recognition Result"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 960, 720)
        cv2.imshow(window_name, show)

        if result.is_recognized:
            self._record_attendance(result)
            print("Attendance recorded for:", result.person_name)

        print("Press any key or wait 5 seconds to close...")
        cv2.waitKey(5000)
        cv2.destroyWindow(window_name)
        return result

    def stop(self) -> None:
        self._running = False
        self._recognition_running = False
        if self._recogn_thread:
            self._recogn_thread.join(timeout=2.0)
        self.camera.stop()
        cv2.destroyAllWindows()
        logger.info("Desktop attendance stopped.")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Desktop Smart Attendance (face recognition)")
    parser.add_argument("--image", help="Path to a single image to recognize (skip live camera)")
    parser.add_argument("--model", default="vggface2",
                        choices=["vggface2", "casia-webface", "buffalo_l", "buffalo_s"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--camera", type=int, default=0, help="Camera device id")
    parser.add_argument("--threshold", type=float, default=0.65, help="Recognition threshold")
    parser.add_argument("--session", default="default", help="Attendance session name")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite database path")
    parser.add_argument("--enrollments", default=str(DEFAULT_ENROLLMENTS),
                        help="Enrollments JSON path")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    app = DesktopAttendanceApp(
        model_type=args.model,
        device=args.device,
        camera_id=args.camera,
        threshold=args.threshold,
        enrollments_path=args.enrollments,
        db_path=args.db,
        session_name=args.session,
    )

    if args.image:
        res = app.recognize_image(args.image)
        print("\nResult:")
        print("  name   :", res.person_name)
        print("  person :", res.person_id)
        print("  sim    :", round(res.similarity, 4))
        print("  recognized:", res.is_recognized)
        return 0 if res.is_recognized else 1

    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
