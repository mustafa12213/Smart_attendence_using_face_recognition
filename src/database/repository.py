"""
Database repository operations for Smart Attendance System.
"""
from datetime import datetime, date
from typing import Optional, List, Dict, Any
from sqlalchemy.orm import Session
from sqlalchemy import and_, or_, func, desc

from .models import Person, AttendanceRecord, EnrollmentImage, SystemConfig, AttendanceSession, AttendanceStatus
from .session import get_session


class PersonRepository:
    """Repository for Person operations."""

    @staticmethod
    def create(
        session: Session,
        person_id: str,
        name: str,
        email: Optional[str] = None,
        department: Optional[str] = None,
        role: str = "student",
    ) -> Person:
        """Create a new person."""
        person = Person(
            person_id=person_id,
            name=name,
            email=email,
            department=department,
            role=role,
        )
        session.add(person)
        session.flush()
        return person

    @staticmethod
    def get_by_id(session: Session, person_id: str) -> Optional[Person]:
        """Get person by external person_id."""
        return session.query(Person).filter(Person.person_id == person_id).first()

    @staticmethod
    def get_by_db_id(session: Session, db_id: int) -> Optional[Person]:
        """Get person by database ID."""
        return session.query(Person).filter(Person.id == db_id).first()

    @staticmethod
    def get_all(session: Session, active_only: bool = True) -> List[Person]:
        """Get all persons."""
        query = session.query(Person)
        if active_only:
            query = query.filter(Person.is_active == True)
        return query.order_by(Person.name).all()

    @staticmethod
    def update(session: Session, person_id: str, **kwargs) -> Optional[Person]:
        """Update person fields."""
        person = PersonRepository.get_by_id(session, person_id)
        if person:
            for key, value in kwargs.items():
                if hasattr(person, key):
                    setattr(person, key, value)
            person.updated_at = datetime.utcnow()
            session.flush()
        return person

    @staticmethod
    def delete(session: Session, person_id: str) -> bool:
        """Delete a person (soft delete by setting inactive)."""
        person = PersonRepository.get_by_id(session, person_id)
        if person:
            person.is_active = False
            session.flush()
            return True
        return False


class AttendanceRepository:
    """Repository for Attendance operations."""

    @staticmethod
    def record_attendance(
        session: Session,
        person_id: str,
        session_id: str,
        status: AttendanceStatus = AttendanceStatus.PRESENT,
        confidence: Optional[float] = None,
        threshold_used: Optional[float] = None,
        device_id: Optional[str] = None,
        location: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> AttendanceRecord:
        """Record attendance for a person."""
        person = PersonRepository.get_by_id(session, person_id)
        if not person:
            raise ValueError(f"Person not found: {person_id}")

        record = AttendanceRecord(
            person_id=person.id,
            session_id=session_id,
            status=status,
            confidence=confidence,
            threshold_used=threshold_used,
            device_id=device_id,
            location=location,
            notes=notes,
        )
        session.add(record)
        session.flush()
        return record

    @staticmethod
    def get_by_session(session: Session, session_id: str) -> List[AttendanceRecord]:
        """Get all attendance records for a session."""
        return session.query(AttendanceRecord).filter(
            AttendanceRecord.session_id == session_id
        ).order_by(AttendanceRecord.timestamp).all()

    @staticmethod
    def get_by_person(session: Session, person_id: str, limit: int = 100) -> List[AttendanceRecord]:
        """Get attendance records for a person."""
        person = PersonRepository.get_by_id(session, person_id)
        if not person:
            return []
        return session.query(AttendanceRecord).filter(
            AttendanceRecord.person_id == person.id
        ).order_by(desc(AttendanceRecord.timestamp)).limit(limit).all()

    @staticmethod
    def get_by_date_range(
        session: Session,
        start_date: datetime,
        end_date: datetime,
        person_id: Optional[str] = None,
    ) -> List[AttendanceRecord]:
        """Get attendance records in date range."""
        query = session.query(AttendanceRecord).filter(
            and_(
                AttendanceRecord.timestamp >= start_date,
                AttendanceRecord.timestamp <= end_date,
            )
        )
        if person_id:
            person = PersonRepository.get_by_id(session, person_id)
            if person:
                query = query.filter(AttendanceRecord.person_id == person.id)
        return query.order_by(AttendanceRecord.timestamp).all()

    @staticmethod
    def get_today_attendance(session: Session, session_id: str) -> Dict[str, Any]:
        """Get today's attendance summary for a session."""
        today_start = datetime.combine(date.today(), datetime.min.time())
        today_end = datetime.combine(date.today(), datetime.max.time())

        records = session.query(AttendanceRecord).filter(
            and_(
                AttendanceRecord.session_id == session_id,
                AttendanceRecord.timestamp >= today_start,
                AttendanceRecord.timestamp <= today_end,
            )
        ).all()

        present = sum(1 for r in records if r.status == AttendanceStatus.PRESENT)
        late = sum(1 for r in records if r.status == AttendanceStatus.LATE)
        absent = sum(1 for r in records if r.status == AttendanceStatus.ABSENT)

        return {
            "session_id": session_id,
            "date": date.today().isoformat(),
            "total": len(records),
            "present": present,
            "late": late,
            "absent": absent,
            "records": [
                {
                    "person_id": r.person.person_id,
                    "name": r.person.name,
                    "timestamp": r.timestamp.isoformat(),
                    "status": r.status.value,
                    "confidence": r.confidence,
                }
                for r in records
            ],
        }

    @staticmethod
    def get_statistics(
        session: Session,
        person_id: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Get attendance statistics."""
        query = session.query(AttendanceRecord)

        if person_id:
            person = PersonRepository.get_by_id(session, person_id)
            if person:
                query = query.filter(AttendanceRecord.person_id == person.id)

        if start_date:
            query = query.filter(AttendanceRecord.timestamp >= start_date)
        if end_date:
            query = query.filter(AttendanceRecord.timestamp <= end_date)

        records = query.all()

        total = len(records)
        present = sum(1 for r in records if r.status == AttendanceStatus.PRESENT)
        late = sum(1 for r in records if r.status == AttendanceStatus.LATE)
        absent = sum(1 for r in records if r.status == AttendanceStatus.ABSENT)
        excused = sum(1 for r in records if r.status == AttendanceStatus.EXCUSED)

        return {
            "total": total,
            "present": present,
            "late": late,
            "absent": absent,
            "excused": excused,
            "attendance_rate": (present + late) / total * 100 if total > 0 else 0,
        }


class EnrollmentRepository:
    """Repository for enrollment images."""

    @staticmethod
    def add_image(
        session: Session,
        person_id: str,
        image_path: str,
        embedding: List[float],
        model_type: str,
        quality_score: Optional[float] = None,
        is_primary: bool = False,
    ) -> EnrollmentImage:
        """Add enrollment image record."""
        person = PersonRepository.get_by_id(session, person_id)
        if not person:
            raise ValueError(f"Person not found: {person_id}")

        import json
        image = EnrollmentImage(
            person_id=person.id,
            image_path=image_path,
            embedding=json.dumps(embedding),
            model_type=model_type,
            quality_score=quality_score,
            is_primary=is_primary,
        )
        session.add(image)
        session.flush()
        return image

    @staticmethod
    def get_embeddings(session: Session, person_id: str, model_type: Optional[str] = None) -> List[List[float]]:
        """Get all embeddings for a person."""
        person = PersonRepository.get_by_id(session, person_id)
        if not person:
            return []

        query = session.query(EnrollmentImage).filter(EnrollmentImage.person_id == person.id)
        if model_type:
            query = query.filter(EnrollmentImage.model_type == model_type)

        import json
        return [json.loads(img.embedding) for img in query.all()]

    @staticmethod
    def get_all_for_person(session: Session, person_id: str) -> List[EnrollmentImage]:
        """Get all enrollment images for a person."""
        person = PersonRepository.get_by_id(session, person_id)
        if not person:
            return []
        return session.query(EnrollmentImage).filter(
            EnrollmentImage.person_id == person.id
        ).all()


class ConfigRepository:
    """Repository for system configuration."""

    @staticmethod
    def get(session: Session, key: str, default: Any = None) -> Any:
        """Get config value."""
        config = session.query(SystemConfig).filter(SystemConfig.key == key).first()
        if config:
            import json
            try:
                return json.loads(config.value)
            except json.JSONDecodeError:
                return config.value
        return default

    @staticmethod
    def set(session: Session, key: str, value: Any, description: Optional[str] = None) -> SystemConfig:
        """Set config value."""
        import json
        config = session.query(SystemConfig).filter(SystemConfig.key == key).first()
        if config:
            config.value = json.dumps(value) if not isinstance(value, str) else value
            config.description = description
        else:
            config = SystemConfig(
                key=key,
                value=json.dumps(value) if not isinstance(value, str) else value,
                description=description,
            )
            session.add(config)
        session.flush()
        return config


class SessionRepository:
    """Repository for attendance sessions."""

    @staticmethod
    def create(
        session: Session,
        session_id: str,
        name: str,
        start_time: datetime,
        end_time: Optional[datetime] = None,
        location: Optional[str] = None,
        description: Optional[str] = None,
        late_threshold_minutes: int = 15,
    ) -> AttendanceSession:
        """Create attendance session."""
        sess = AttendanceSession(
            session_id=session_id,
            name=name,
            start_time=start_time,
            end_time=end_time,
            location=location,
            description=description,
            late_threshold_minutes=late_threshold_minutes,
        )
        session.add(sess)
        session.flush()
        return sess

    @staticmethod
    def get_by_id(session: Session, session_id: str) -> Optional[AttendanceSession]:
        """Get session by session_id."""
        return session.query(AttendanceSession).filter(
            AttendanceSession.session_id == session_id
        ).first()

    @staticmethod
    def get_active(session: Session) -> List[AttendanceSession]:
        """Get all active sessions."""
        return session.query(AttendanceSession).filter(
            AttendanceSession.is_active == True
        ).order_by(desc(AttendanceSession.start_time)).all()

    @staticmethod
    def get_current(session: Session) -> Optional[AttendanceSession]:
        """Get currently active session (based on time)."""
        now = datetime.utcnow()
        return session.query(AttendanceSession).filter(
            and_(
                AttendanceSession.is_active == True,
                AttendanceSession.start_time <= now,
                or_(
                    AttendanceSession.end_time.is_(None),
                    AttendanceSession.end_time >= now,
                ),
            )
        ).first()