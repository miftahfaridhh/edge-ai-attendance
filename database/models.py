"""
Database models for attendance system.

Defines Employee, FaceEmbedding, and Attendance tables.
"""

import uuid
from datetime import datetime
from typing import List, Optional

from sqlalchemy import (
    Column, String, Boolean, Float, DateTime, ForeignKey, Text, Integer, LargeBinary,
    Index, UniqueConstraint
)
from sqlalchemy.dialects.postgresql import UUID, ARRAY
from sqlalchemy.orm import relationship, Mapped, mapped_column

from .base import Base


class Employee(Base):
    """Employee model."""

    __tablename__ = "employees"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    employee_id: Mapped[str] = mapped_column(
        String(50),
        unique=True,
        index=True,
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    email: Mapped[Optional[str]] = mapped_column(String(255), unique=True, nullable=True)
    phone: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    department: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    position: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    photo_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    is_enrolled: Mapped[bool] = mapped_column(Boolean, default=False)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )

    # Relationships
    face_embeddings: Mapped[List["FaceEmbedding"]] = relationship(
        "FaceEmbedding",
        back_populates="employee",
        cascade="all, delete-orphan",
    )
    attendance_records: Mapped[List["Attendance"]] = relationship(
        "Attendance",
        back_populates="employee",
        cascade="all, delete-orphan",
    )

    def __repr__(self):
        return f"<Employee {self.employee_id}: {self.name}>"

    def to_dict(self):
        """Convert to dictionary."""
        return {
            "id": str(self.id),
            "employee_id": self.employee_id,
            "name": self.name,
            "email": self.email,
            "phone": self.phone,
            "department": self.department,
            "position": self.position,
            "photo_url": self.photo_url,
            "is_active": self.is_active,
            "is_enrolled": self.is_enrolled,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class FaceEmbedding(Base):
    """Face embedding model."""

    __tablename__ = "face_embeddings"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    employee_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("employees.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Embedding stored as binary (pickle or raw bytes)
    embedding: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    embedding_size: Mapped[int] = mapped_column(Integer, default=512)

    # Metadata
    angle: Mapped[str] = mapped_column(String(20), default="front")  # front, left, right, up, down
    quality_score: Mapped[float] = mapped_column(Float, default=1.0)
    image_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    # Relationships
    employee: Mapped["Employee"] = relationship("Employee", back_populates="face_embeddings")

    __table_args__ = (
        Index("idx_embedding_employee_angle", "employee_id", "angle"),
    )

    def __repr__(self):
        return f"<FaceEmbedding {self.id} for employee {self.employee_id}>"

    def to_dict(self):
        """Convert to dictionary (without embedding)."""
        return {
            "id": str(self.id),
            "employee_id": str(self.employee_id),
            "angle": self.angle,
            "quality_score": self.quality_score,
            "embedding_size": self.embedding_size,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class Attendance(Base):
    """Attendance record model."""

    __tablename__ = "attendance"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    employee_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("employees.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Timestamps
    check_in_time: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    check_out_time: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    # Recognition metadata
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    liveness_score: Mapped[float] = mapped_column(Float, default=0.0)

    # Status
    status: Mapped[str] = mapped_column(String(20), default="present")  # present, late, early_leave, absent
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Device info
    device_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    location: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )

    # Relationships
    employee: Mapped["Employee"] = relationship("Employee", back_populates="attendance_records")

    __table_args__ = (
        Index("idx_attendance_date", "check_in_time"),
        Index("idx_attendance_employee_date", "employee_id", "check_in_time"),
    )

    def __repr__(self):
        return f"<Attendance {self.id} - {self.employee_id} @ {self.check_in_time}>"

    @property
    def duration_minutes(self) -> Optional[int]:
        """Calculate duration in minutes."""
        if self.check_out_time:
            delta = self.check_out_time - self.check_in_time
            return int(delta.total_seconds() / 60)
        return None

    def to_dict(self):
        """Convert to dictionary."""
        return {
            "id": str(self.id),
            "employee_id": str(self.employee_id),
            "check_in_time": self.check_in_time.isoformat() if self.check_in_time else None,
            "check_out_time": self.check_out_time.isoformat() if self.check_out_time else None,
            "duration_minutes": self.duration_minutes,
            "confidence": self.confidence,
            "liveness_score": self.liveness_score,
            "status": self.status,
            "notes": self.notes,
            "device_id": self.device_id,
            "location": self.location,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class AuditLog(Base):
    """Audit log for tracking system events."""

    __tablename__ = "audit_logs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    # Event details
    event_type: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    event_data: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Actor
    actor_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    actor_type: Mapped[str] = mapped_column(String(20), default="system")  # system, admin, employee

    # Target
    target_type: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    target_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    # Request info
    ip_address: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    user_agent: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)

    __table_args__ = (
        Index("idx_audit_type_date", "event_type", "created_at"),
    )

    def __repr__(self):
        return f"<AuditLog {self.event_type} @ {self.created_at}>"

    def to_dict(self):
        """Convert to dictionary."""
        return {
            "id": str(self.id),
            "event_type": self.event_type,
            "event_data": self.event_data,
            "actor_id": self.actor_id,
            "actor_type": self.actor_type,
            "target_type": self.target_type,
            "target_id": self.target_id,
            "ip_address": self.ip_address,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
