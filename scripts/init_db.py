#!/usr/bin/env python
"""
Initialize database with sample data.
"""
import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.database.session import init_db
from src.database.repository import PersonRepository, SessionRepository
from src.database.models import AttendanceStatus
from datetime import datetime, timedelta


def create_sample_data():
    """Create sample persons and sessions."""
    # Initialize database
    db_path = Path(__file__).parent.parent / "data" / "attendance.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = init_db(f"sqlite:///{db_path}")
    print(f"Database initialized at {db_path}")

    from src.database.session import get_session

    with get_session() as session:
        # Create sample persons
        persons = [
            ("STU001", "Ahmed Hassan", "ahmed.hassan@university.edu", "Computer Science", "student"),
            ("STU002", "Fatima Ali", "fatima.ali@university.edu", "Computer Science", "student"),
            ("STU003", "Mohamed Omar", "mohamed.omar@university.edu", "Electrical Engineering", "student"),
            ("STU004", "Aisha Mahmoud", "aisha.mahmoud@university.edu", "Mechanical Engineering", "student"),
            ("EMP001", "Dr. Khalid Ibrahim", "khalid.ibrahim@university.edu", "Computer Science", "teacher"),
            ("EMP002", "Prof. Layla Hassan", "layla.hassan@university.edu", "Electrical Engineering", "teacher"),
        ]

        for person_id, name, email, dept, role in persons:
            existing = PersonRepository.get_by_id(session, person_id)
            if not existing:
                PersonRepository.create(session, person_id, name, email, dept, role)
                print(f"Created person: {name} ({person_id})")
            else:
                print(f"Person already exists: {name} ({person_id})")

        # Create sample sessions
        now = datetime.utcnow()
        sessions = [
            ("CS101-L01", "CS101 - Introduction to Programming - Lecture 1",
             now + timedelta(days=1), now + timedelta(days=1, hours=2),
             "Room 101, Building A", "Introduction to Python basics"),
            ("CS101-L02", "CS101 - Introduction to Programming - Lecture 2",
             now + timedelta(days=3), now + timedelta(days=3, hours=2),
             "Room 101, Building A", "Control structures and loops"),
            ("EE201-L01", "EE201 - Circuit Analysis - Lecture 1",
             now + timedelta(days=2), now + timedelta(days=2, hours=2),
             "Lab 201, Building B", "Ohm's law and Kirchhoff's laws"),
        ]

        for session_id, name, start, end, location, desc in sessions:
            existing = SessionRepository.get_by_id(session, session_id)
            if not existing:
                SessionRepository.create(
                    session, session_id, name, start, end, location, desc, 15
                )
                print(f"Created session: {name}")
            else:
                print(f"Session already exists: {name}")

    print("\nSample data created successfully!")


if __name__ == "__main__":
    create_sample_data()