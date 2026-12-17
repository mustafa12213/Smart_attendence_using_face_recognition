#!/usr/bin/env python
"""
Headless Smart Attendance - terminal only, no GUI windows.
"""
import sys
import time
import csv
import cv2
import numpy as np
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.attendance.camera import CameraManager, CameraConfig
from src.core.recognizer import FaceRecognizer, ModelType
from src.database.session import init_db, get_session
from src.database.repository import PersonRepository, AttendanceRepository
from src.database.models import AttendanceStatus

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = PROJECT_ROOT / "data" / "headless_snapshots"
CSV_PATH = PROJECT_ROOT / "data" / "headless_attendance.csv"


def main():
    # Initialize database
    init_db(f"sqlite:///{PROJECT_ROOT / 'data' / 'attendance.db'}")

    # Load face recognizer with enrollments
    recognizer = FaceRecognizer(
        model_type=ModelType.VGGFACE2,
        device="cpu",
        identification_threshold=0.65,
    )
    n = recognizer.load(PROJECT_ROOT / "data" / "enrollments.json")
    print(f"Loaded {n} enrolled people.")

    # Start camera
    camera = CameraManager(CameraConfig(device_id=0))
    if not camera.start():
        print("Failed to open camera")
        return 1

    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.exists():
        with open(CSV_PATH, "w", newline="") as f:
            csv.writer(f).writerow(["timestamp", "person_id", "name", "similarity"])

    last_attendance = {}
    cooldown = 5.0  # seconds between recordings for same person

    print("Camera started. Looking for faces...")
    print("Press Ctrl+C to stop.\n")

    try:
        while True:
            frame = camera.get_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = recognizer.identify(rgb)

            now = time.time()
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            if result.is_recognized and result.person_id:
                name = result.person_name or result.person_id
                sim = result.similarity
                last = last_attendance.get(result.person_id, 0)

                if now - last >= cooldown:
                    last_attendance[result.person_id] = now

                    # Record in database
                    with get_session() as session:
                        person = PersonRepository.get_by_id(session, result.person_id)
                        if person is None:
                            person = PersonRepository.create(
                                session=session,
                                person_id=result.person_id,
                                name=name,
                            )
                        AttendanceRepository.record_attendance(
                            session=session,
                            person_id=result.person_id,
                            session_id="headless",
                            status=AttendanceStatus.PRESENT,
                            confidence=sim,
                            threshold_used=result.threshold_used,
                            device_id="camera_0",
                            location="headless",
                        )

                    # Append to CSV log
                    with open(CSV_PATH, "a", newline="") as f:
                        csv.writer(f).writerow([ts, result.person_id, name, round(sim, 4)])

                    # Save snapshot image
                    snap = SNAPSHOT_DIR / f"{result.person_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(snap), frame)

                    print(
                        f"[{ts}] {name} (sim={sim:.3f}) -> Attendance recorded. Snapshot: {snap.name}"
                    )
                else:
                    print(f"[{ts}] {name} (sim={sim:.3f}) -> Cooldown, skipping.")
            else:
                print(f"[{ts}] Unknown person")

            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        camera.stop()

    return 0


if __name__ == "__main__":
    sys.exit(main())
