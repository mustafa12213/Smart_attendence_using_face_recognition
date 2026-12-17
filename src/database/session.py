"""
Database session management.
"""
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool

from .models import Base

# Global engine and session factory
_engine: Optional[Engine] = None
_session_factory: Optional[sessionmaker] = None


def init_db(database_url: str = "sqlite:///attendance.db", echo: bool = False) -> Engine:
    """
    Initialize database engine and create tables.

    Args:
        database_url: SQLAlchemy database URL
        echo: Enable SQL logging

    Returns:
        SQLAlchemy Engine
    """
    global _engine, _session_factory

    # SQLite specific config for better concurrency
    if database_url.startswith("sqlite"):
        _engine = create_engine(
            database_url,
            echo=echo,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        # Enable WAL mode for better concurrency
        @event.listens_for(_engine, "connect")
        def set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    else:
        _engine = create_engine(database_url, echo=echo)

    _session_factory = sessionmaker(bind=_engine, expire_on_commit=False)

    # Create all tables
    Base.metadata.create_all(_engine)

    return _engine


def get_engine() -> Engine:
    """Get the database engine."""
    if _engine is None:
        return init_db()
    return _engine


def get_session_factory() -> sessionmaker:
    """Get the session factory."""
    if _session_factory is None:
        init_db()
    return _session_factory


@contextmanager
def get_session() -> Generator[Session, None, None]:
    """
    Context manager for database sessions.
    Automatically commits on success, rolls back on exception.
    """
    factory = get_session_factory()
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency for database sessions."""
    with get_session() as session:
        yield session


def close_db():
    """Close database connections."""
    global _engine, _session_factory
    if _engine:
        _engine.dispose()
    _engine = None
    _session_factory = None