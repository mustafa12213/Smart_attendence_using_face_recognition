"""
Camera management for attendance system.
"""
import cv2
import numpy as np
import threading
import time
import logging
from typing import Optional, Callable, Generator, Tuple
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class CameraConfig:
    """Camera configuration."""
    device_id: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    backend: int = cv2.CAP_ANY  # CAP_DSHOW for Windows, CAP_V4L2 for Linux


class CameraManager:
    """
    Manages camera capture with threading for smooth frame reading.
    """

    def __init__(self, config: Optional[CameraConfig] = None):
        self.config = config or CameraConfig()
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._frame_callback: Optional[Callable[[np.ndarray], None]] = None

    def start(self) -> bool:
        """Start camera capture."""
        if self._running:
            return True

        self._cap = cv2.VideoCapture(self.config.device_id, self.config.backend)
        if not self._cap.isOpened():
            logger.error(f"Failed to open camera {self.config.device_id}")
            return False

        # Set camera properties
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.config.fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency

        # Verify settings
        actual_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self._cap.get(cv2.CAP_PROP_FPS)
        logger.info(f"Camera started: {actual_width}x{actual_height} @ {actual_fps}fps")

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return True

    def _capture_loop(self):
        """Background thread for continuous frame capture."""
        while self._running and self._cap and self._cap.isOpened():
            ret, frame = self._cap.read()
            if not ret:
                logger.warning("Failed to read frame from camera")
                time.sleep(0.01)
                continue

            with self._lock:
                self._frame = frame.copy()

            if self._frame_callback:
                try:
                    self._frame_callback(frame)
                except Exception as e:
                    logger.error(f"Frame callback error: {e}")

            # Small sleep to prevent CPU overuse
            time.sleep(0.001)

    def stop(self):
        """Stop camera capture."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._cap:
            self._cap.release()
            self._cap = None
        logger.info("Camera stopped")

    def get_frame(self) -> Optional[np.ndarray]:
        """Get latest frame (thread-safe)."""
        with self._lock:
            if self._frame is not None:
                return self._frame.copy()
        return None

    def set_frame_callback(self, callback: Callable[[np.ndarray], None]):
        """Set callback for each new frame."""
        self._frame_callback = callback

    def is_running(self) -> bool:
        return self._running and self._cap is not None and self._cap.isOpened()

    def get_properties(self) -> dict:
        """Get current camera properties."""
        if not self._cap:
            return {}
        return {
            "width": int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": self._cap.get(cv2.CAP_PROP_FPS),
            "backend": self._cap.getBackendName(),
        }

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


def list_cameras(max_check: int = 10) -> list:
    """List available camera devices."""
    available = []
    for i in range(max_check):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append({
                    "id": i,
                    "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    "fps": cap.get(cv2.CAP_PROP_FPS),
                })
            cap.release()
    return available