"""
Attendance service for real-time face recognition.
"""
from .service import AttendanceService
from .camera import CameraManager

__all__ = ["AttendanceService", "CameraManager"]