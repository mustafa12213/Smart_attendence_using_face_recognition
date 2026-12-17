"""
Unit tests for database layer.
"""
import pytest
import sys
from pathlib import Path
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.database.session import init_db, get_session
from src.database.repository import (
    PersonRepository,
    AttendanceRepository,
    SessionRepository,
    ConfigRepository,
)
from src.database.models import Person, AttendanceRecord, AttendanceSession, AttendanceStatus


@pytest.fixture
def db_session():
    """Create a test database session."""
    engine = init_db("sqlite:///:memory:")
    with get_session() as session:
        yield session


@pytest.fixture
def test_person(db_session):
    """Create a test person."""
    return PersonRepository.create(db_session, "TEST001", "Test User")


class TestPersonRepository:
    """Test Person repository operations."""

    def test_create_person(self, db_session):
        person = PersonRepository.create(
            db_session,
            person_id="TEST001",
            name="Test User",
            email="test@example.com",
            department="CS",
            role="student",
        )
        assert person.id is not None
        assert person.person_id == "TEST001"
        assert person.name == "Test User"

    def test_get_by_id(self, db_session):
        PersonRepository.create(db_session, "TEST001", "Test User")
        person = PersonRepository.get_by_id(db_session, "TEST001")
        assert person is not None
        assert person.person_id == "TEST001"

    def test_get_by_id_not_found(self, db_session):
        person = PersonRepository.get_by_id(db_session, "NONEXISTENT")
        assert person is None

    def test_get_all(self, db_session):
        PersonRepository.create(db_session, "TEST001", "User 1")
        PersonRepository.create(db_session, "TEST002", "User 2")
        persons = PersonRepository.get_all(db_session)
        assert len(persons) == 2

    def test_update_person(self, db_session):
        PersonRepository.create(db_session, "TEST001", "Original Name")
        updated = PersonRepository.update(db_session, "TEST001", name="Updated Name")
        assert updated.name == "Updated Name"

    def test_delete_person(self, db_session):
        PersonRepository.create(db_session, "TEST001", "Test User")
        result = PersonRepository.delete(db_session, "TEST001")
        assert result is True
        person = PersonRepository.get_by_id(db_session, "TEST001")
        assert person.is_active is False


class TestAttendanceRepository:
    """Test Attendance repository operations."""

    def test_record_attendance(self, db_session, test_person):
        record = AttendanceRepository.record_attendance(
            db_session,
            person_id="TEST001",
            session_id="SESSION001",
            status=AttendanceStatus.PRESENT,
            confidence=0.95,
            threshold_used=0.65,
        )
        assert record.id is not None
        assert record.person_id == test_person.id
        assert record.session_id == "SESSION001"
        assert record.status == AttendanceStatus.PRESENT

    def test_get_by_session(self, db_session, test_person):
        AttendanceRepository.record_attendance(db_session, "TEST001", "SESSION001")
        AttendanceRepository.record_attendance(db_session, "TEST001", "SESSION001")
        records = AttendanceRepository.get_by_session(db_session, "SESSION001")
        assert len(records) == 2

    def test_get_by_person(self, db_session, test_person):
        AttendanceRepository.record_attendance(db_session, "TEST001", "SESSION001")
        AttendanceRepository.record_attendance(db_session, "TEST001", "SESSION002")
        records = AttendanceRepository.get_by_person(db_session, "TEST001")
        assert len(records) == 2

    def test_get_today_attendance(self, db_session, test_person):
        AttendanceRepository.record_attendance(db_session, "TEST001", "SESSION001")
        today = AttendanceRepository.get_today_attendance(db_session, "SESSION001")
        assert today["total"] == 1
        assert today["present"] == 1

    def test_get_statistics(self, db_session, test_person):
        AttendanceRepository.record_attendance(db_session, "TEST001", "SESSION001", AttendanceStatus.PRESENT)
        AttendanceRepository.record_attendance(db_session, "TEST001", "SESSION001", AttendanceStatus.LATE)
        stats = AttendanceRepository.get_statistics(db_session)
        assert stats["total"] == 2
        assert stats["present"] == 1
        assert stats["late"] == 1


class TestSessionRepository:
    """Test Session repository operations."""

    def test_create_session(self, db_session):
        now = datetime.utcnow()
        session = SessionRepository.create(
            db_session,
            session_id="SESSION001",
            name="Test Session",
            start_time=now,
            end_time=now + timedelta(hours=2),
            location="Room 101",
        )
        assert session.id is not None
        assert session.session_id == "SESSION001"

    def test_get_by_id(self, db_session):
        now = datetime.utcnow()
        SessionRepository.create(db_session, "SESSION001", "Test", now)
        session = SessionRepository.get_by_id(db_session, "SESSION001")
        assert session is not None

    def test_get_active(self, db_session):
        now = datetime.utcnow()
        SessionRepository.create(
            db_session,
            session_id="SESSION001",
            name="Active",
            start_time=now - timedelta(hours=1),
            end_time=now + timedelta(hours=1),
        )
        SessionRepository.create(
            db_session,
            session_id="SESSION002",
            name="Inactive",
            start_time=now,
            end_time=now + timedelta(hours=1),
        )
        # Manually set is_active to False for second session
        from src.database.session import get_session as get_session_ctx
        with get_session_ctx() as s:
            sess = SessionRepository.get_by_id(s, "SESSION002")
            sess.is_active = False
            s.flush()

        active = SessionRepository.get_active(db_session)
        assert len(active) == 1
        assert active[0].session_id == "SESSION001"

    def test_get_current(self, db_session):
        now = datetime.utcnow()
        SessionRepository.create(
            db_session,
            session_id="SESSION001",
            name="Current",
            start_time=now - timedelta(minutes=30),
            end_time=now + timedelta(hours=1),
        )
        SessionRepository.create(
            db_session,
            session_id="SESSION002",
            name="Future",
            start_time=now + timedelta(hours=2),
            end_time=now + timedelta(hours=3),
        )
        current = SessionRepository.get_current(db_session)
        assert current is not None
        assert current.session_id == "SESSION001"


class TestConfigRepository:
    """Test Configuration repository operations."""

    def test_set_and_get(self, db_session):
        ConfigRepository.set(db_session, "test_key", "test_value", "Test description")
        value = ConfigRepository.get(db_session, "test_key")
        assert value == "test_value"

    def test_get_default(self, db_session):
        value = ConfigRepository.get(db_session, "nonexistent", "default_value")
        assert value == "default_value"

    def test_update(self, db_session):
        ConfigRepository.set(db_session, "key", "value1")
        ConfigRepository.set(db_session, "key", "value2")
        value = ConfigRepository.get(db_session, "key")
        assert value == "value2"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])