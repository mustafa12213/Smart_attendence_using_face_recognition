#!/usr/bin/env python
"""
Run the attendance service directly.
"""
import sys
import signal
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.attendance.service import AttendanceService, AttendanceConfig
from src.core.recognizer import ModelType
from src.attendance.camera import CameraConfig
from src.database.session import init_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run Smart Attendance Service")
    parser.add_argument("--session", help="Session ID to use")
    parser.add_argument("--model", default="vggface2", choices=["vggface2", "casia-webface", "buffalo_l"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--no-camera", action="store_true", help="Run without camera (for testing)")
    args = parser.parse_args()

    # Initialize database
    project_root = Path(__file__).parent.parent
    db_path = project_root / "data" / "attendance.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    init_db(f"sqlite:///{db_path}")

    # Configure service
    config = AttendanceConfig(
        model_type=ModelType(args.model),
        device=args.device,
        identification_threshold=args.threshold,
        camera_config=CameraConfig(device_id=args.camera),
    )

    service = AttendanceService(config)

    if args.session:
        if not service.start_session(args.session):
            logger.error(f"Failed to start session: {args.session}")
            return 1

    # Handle graceful shutdown
    def signal_handler(signum, frame):
        logger.info("Shutdown signal received")
        service.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Start service
    if not service.start():
        logger.error("Failed to start attendance service")
        return 1

    logger.info("Attendance service running. Press Ctrl+C to stop.")

    try:
        # Keep running
        import time
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        service.stop()
        logger.info("Attendance service stopped")

    return 0


if __name__ == "__main__":
    sys.exit(main())