"""
SQLAlchemy models for Smart Attendance System.
"""
from datetime import datetime
from typing import Optional, List
from sqlalchemy import (
    Column, Integer, String, DateTime, Float, Boolean, ForeignKey, Index, Text, Enum as SQLEnum
)
from sqlalchemy.orm import relationship, declarative_base
import enum

Base = declarative_base()


class AttendanceStatus(str, enum.Enum):
    """Attendance status enumeration."""
    PRESENT = "present"
    LATE = "late"
    ABSENT = "absent"
    EXCUSED = "excused"


class Person(Base):
    """Person (student/employee) model."""
    __tablename__ = "persons"

    id = Column(Integer, primary_key=True, autoincrement=True)
    person_id = Column(String(64), unique=True, nullable=False, index=True)  # External ID
    name = Column(String(128), nullable=False)
    email = Column(String(256), nullable=True)
    department = Column(String(128), nullable=True)
    role = Column(String(64), nullable=True, default="student")  # student, employee, teacher
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    # Relationships
    attendance_records = relationship("AttendanceRecord", back_populates="person", cascade="all, delete-orphan")
    enrollment_images = relationship("EnrollmentImage", back_populates="person", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Person(id={self.id}, person_id={self.person_id}, name={self.name})>"


class AttendanceRecord(Base):
    """Attendance record model."""
    __tablename__ = "attendance_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    person_id = Column(Integer, ForeignKey("persons.id", ondelete="CASCADE"), nullable=False, index=True)
    session_id = Column(String(64), nullable=False, index=True)  # Group records by session
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    status = Column(SQLEnum(AttendanceStatus), default=AttendanceStatus.PRESENT, nullable=False)
    confidence = Column(Float, nullable=True)  # Recognition confidence/similarity
    threshold_used = Column(Float, nullable=True)
    device_id = Column(String(64), nullable=True)  # Camera/device identifier
    location = Column(String(256), nullable=True)  # Room/location
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    person = relationship("Person", back_populates="attendance_records")

    # Composite index for common queries
    __table_args__ = (
        Index("ix_attendance_person_session", "person_id", "session_id"),
        Index("ix_attendance_session_timestamp", "session_id", "timestamp"),
    )

    def __repr__(self):
        return f"<AttendanceRecord(id={self.id}, person_id={self.person_id}, session={self.session_id}, status={self.status})>"


class EnrollmentImage(Base):
    """Stores enrollment images metadata and embeddings."""
    __tablename__ = "enrollment_images"

    id = Column(Integer, primary_key=True, autoincrement=True)
    person_id = Column(Integer, ForeignKey("persons.id", ondelete="CASCADE"), nullable=False, index=True)
    image_path = Column(String(512), nullable=False)  # Relative path to stored image
    embedding = Column(Text, nullable=False)  # JSON array of floats
    model_type = Column(String(32), nullable=False)  # vggface2, casia-webface, buffalo_l
    quality_score = Column(Float, nullable=True)  # Face quality score
    is_primary = Column(Boolean, default=False, nullable=False)  # Primary enrollment image
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    person = relationship("Person", back_populates="enrollment_images")

    def __repr__(self):
        return f"<EnrollmentImage(id={self.id}, person_id={self.person_id}, model={self.model_type})>"


class SystemConfig(Base):
    """System configuration key-value store."""
    __tablename__ = "system_config"

    key = Column(String(128), primary_key=True)
    value = Column(Text, nullable=False)
    description = Column(Text, nullable=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    def __repr__(self):
        return f"<SystemConfig(key={self.key}, value={self.value[:50]}...)>"


class AttendanceSession(Base):
    """Attendance session (class, meeting, shift)."""
    __tablename__ = "attendance_sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), unique=True, nullable=False, index=True)
    name = Column(String(256), nullable=False)  # e.g., "CS101 - Lecture 5"
    description = Column(Text, nullable=True)
    start_time = Column(DateTime, nullable=False)
    end_time = Column(DateTime, nullable=True)
    location = Column(String(256), nullable=True)
    late_threshold_minutes = Column(Integer, default=15, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    def __repr__(self):
        return f"<AttendanceSession(id={self.id}, session_id={self.session_id}, name={self.name})>"