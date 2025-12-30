"""Attendance schemas."""

from datetime import datetime, date
from typing import Optional, List
from uuid import UUID

from pydantic import BaseModel, Field


class AttendanceBase(BaseModel):
    """Base attendance schema."""
    employee_id: UUID
    check_in_time: datetime
    check_out_time: Optional[datetime] = None
    confidence: float = Field(default=0.0, ge=0, le=1)
    liveness_score: float = Field(default=0.0, ge=0, le=1)
    status: str = "present"
    notes: Optional[str] = None
    device_id: Optional[str] = None
    location: Optional[str] = None


class AttendanceCreate(BaseModel):
    """Attendance creation schema (for manual entries)."""
    employee_id: UUID
    check_in_time: Optional[datetime] = None
    notes: Optional[str] = None


class AttendanceCheckOut(BaseModel):
    """Check-out schema."""
    check_out_time: Optional[datetime] = None


class AttendanceResponse(AttendanceBase):
    """Attendance response schema."""
    id: UUID
    duration_minutes: Optional[int] = None
    created_at: datetime

    class Config:
        from_attributes = True


class AttendanceWithEmployee(AttendanceResponse):
    """Attendance with employee info."""
    employee_name: str
    employee_department: Optional[str] = None


class AttendanceListResponse(BaseModel):
    """Attendance list response."""
    items: List[AttendanceResponse]
    total: int
    skip: int
    limit: int


class AttendanceSummary(BaseModel):
    """Daily attendance summary."""
    date: date
    total_check_ins: int
    total_check_outs: int
    unique_employees: int
    on_time: int
    late: int
    early_leave: int


class AttendanceReport(BaseModel):
    """Attendance report."""
    start_date: date
    end_date: date
    total_days: int
    total_records: int
    summary_by_day: List[AttendanceSummary]
    employee_stats: List[dict]


class AttendanceFilter(BaseModel):
    """Attendance filter parameters."""
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    employee_id: Optional[UUID] = None
    department: Optional[str] = None
    status: Optional[str] = None
    skip: int = Field(default=0, ge=0)
    limit: int = Field(default=100, ge=1, le=1000)
