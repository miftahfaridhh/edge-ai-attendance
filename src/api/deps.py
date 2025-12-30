"""API dependencies."""

import logging
from typing import AsyncGenerator, Optional

from fastapi import Request

from database import get_session, AsyncSession

logger = logging.getLogger(__name__)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Get database session for dependency injection."""
    async for session in get_session():
        yield session


def get_face_pipeline(request: Request):
    """
    Get face pipeline from app state.

    The pipeline is initialized during app startup.
    """
    return getattr(request.app.state, "face_pipeline", None)


def get_attendance_tracker(request: Request):
    """
    Get attendance tracker from app state.

    The tracker is initialized during app startup.
    """
    return getattr(request.app.state, "attendance_tracker", None)
