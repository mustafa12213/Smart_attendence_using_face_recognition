"""
Database layer for Smart Attendance System.
"""
from .models import Base, Person, AttendanceRecord, EnrollmentImage, SystemConfig
from .session import get_db, init_db, get_session

__all__ = [
    "Base",
    "Person",
    "AttendanceRecord",
    "EnrollmentImage",
    "SystemConfig",
    "get_db",
    "init_db",
    "get_session",
]