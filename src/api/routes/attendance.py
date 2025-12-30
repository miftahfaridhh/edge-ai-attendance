"""Attendance API routes."""

import logging
from datetime import datetime, date, timedelta
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query

from src.api.schemas import (
    AttendanceCreate,
    AttendanceCheckOut,
    AttendanceResponse,
    AttendanceListResponse,
    AttendanceFilter,
)
from src.api.deps import get_db_session, get_attendance_tracker
from database import AttendanceRepository, EmployeeRepository

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/attendance", tags=["attendance"])


@router.get("", response_model=AttendanceListResponse)
async def list_attendance(
    start_date: Optional[datetime] = Query(None),
    end_date: Optional[datetime] = Query(None),
    employee_id: Optional[str] = Query(None),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db = Depends(get_db_session),
):
    """List attendance records with filters."""
    repo = AttendanceRepository(db)
    emp_repo = EmployeeRepository(db)

    # Default to today if no dates provided
    if not start_date:
        start_date = datetime.combine(date.today(), datetime.min.time())
    if not end_date:
        end_date = datetime.combine(date.today(), datetime.max.time())

    # Get employee UUID if employee_id provided
    emp_uuid = None
    if employee_id:
        employee = await emp_repo.get_by_employee_id(employee_id)
        if employee:
            emp_uuid = employee.id

    records = await repo.get_by_date_range(
        start_date=start_date,
        end_date=end_date,
        employee_id=emp_uuid,
        skip=skip,
        limit=limit,
    )

    return AttendanceListResponse(
        items=[AttendanceResponse.model_validate(r) for r in records],
        total=len(records),  # TODO: Add count query
        skip=skip,
        limit=limit,
    )


@router.get("/today")
async def get_today_attendance(
    db = Depends(get_db_session),
    tracker = Depends(get_attendance_tracker),
):
    """Get today's attendance summary."""
    repo = AttendanceRepository(db)
    summary = await repo.get_today_summary()

    # Get checked-in employees from tracker
    checked_in = tracker.get_checked_in_employees() if tracker else []

    return {
        **summary,
        "currently_checked_in": len(checked_in),
        "checked_in_employees": checked_in,
    }


@router.get("/employee/{employee_id}")
async def get_employee_attendance(
    employee_id: str,
    start_date: Optional[datetime] = Query(None),
    end_date: Optional[datetime] = Query(None),
    db = Depends(get_db_session),
):
    """Get attendance records for specific employee."""
    emp_repo = EmployeeRepository(db)
    att_repo = AttendanceRepository(db)

    employee = await emp_repo.get_by_employee_id(employee_id)
    if not employee:
        raise HTTPException(status_code=404, detail="Employee not found")

    # Default to last 30 days
    if not start_date:
        start_date = datetime.now() - timedelta(days=30)
    if not end_date:
        end_date = datetime.now()

    records = await att_repo.get_by_date_range(
        start_date=start_date,
        end_date=end_date,
        employee_id=employee.id,
    )

    return {
        "employee_id": employee_id,
        "employee_name": employee.name,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "records": [AttendanceResponse.model_validate(r) for r in records],
        "total_records": len(records),
    }


@router.post("", response_model=AttendanceResponse, status_code=201)
async def create_attendance(
    attendance: AttendanceCreate,
    db = Depends(get_db_session),
):
    """Create manual attendance record."""
    emp_repo = EmployeeRepository(db)
    att_repo = AttendanceRepository(db)

    # Verify employee exists
    employee = await emp_repo.get_by_id(attendance.employee_id)
    if not employee:
        raise HTTPException(status_code=404, detail="Employee not found")

    record = await att_repo.create_check_in(
        employee_id=attendance.employee_id,
        confidence=1.0,  # Manual entry
        liveness_score=1.0,
    )

    return AttendanceResponse.model_validate(record)


@router.patch("/{attendance_id}/checkout", response_model=AttendanceResponse)
async def checkout(
    attendance_id: UUID,
    checkout: AttendanceCheckOut,
    db = Depends(get_db_session),
):
    """Update attendance with check-out time."""
    repo = AttendanceRepository(db)

    record = await repo.update_check_out(
        id=attendance_id,
        check_out_time=checkout.check_out_time,
    )

    if not record:
        raise HTTPException(status_code=404, detail="Attendance record not found")

    return AttendanceResponse.model_validate(record)


@router.get("/report")
async def get_attendance_report(
    start_date: datetime = Query(...),
    end_date: datetime = Query(...),
    department: Optional[str] = Query(None),
    db = Depends(get_db_session),
):
    """Generate attendance report for date range."""
    emp_repo = EmployeeRepository(db)
    att_repo = AttendanceRepository(db)

    # Get all records in range
    records = await att_repo.get_by_date_range(
        start_date=start_date,
        end_date=end_date,
        limit=10000,  # High limit for reports
    )

    # Group by date
    daily_summary = {}
    for record in records:
        day = record.check_in_time.date()
        if day not in daily_summary:
            daily_summary[day] = {
                "date": day.isoformat(),
                "check_ins": 0,
                "check_outs": 0,
                "unique_employees": set(),
            }

        daily_summary[day]["check_ins"] += 1
        if record.check_out_time:
            daily_summary[day]["check_outs"] += 1
        daily_summary[day]["unique_employees"].add(str(record.employee_id))

    # Convert sets to counts
    summary_list = []
    for day, data in sorted(daily_summary.items()):
        summary_list.append({
            "date": data["date"],
            "check_ins": data["check_ins"],
            "check_outs": data["check_outs"],
            "unique_employees": len(data["unique_employees"]),
        })

    return {
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "total_records": len(records),
        "total_days": len(daily_summary),
        "daily_summary": summary_list,
    }


@router.get("/stats")
async def get_attendance_stats(
    tracker = Depends(get_attendance_tracker),
):
    """Get real-time attendance statistics."""
    if not tracker:
        return {"error": "Attendance tracker not available"}

    return tracker.get_statistics()


@router.post("/force-checkout-all")
async def force_checkout_all(
    tracker = Depends(get_attendance_tracker),
):
    """Force checkout all employees (end of day operation)."""
    if not tracker:
        raise HTTPException(status_code=503, detail="Attendance tracker not available")

    tracker.force_checkout_all()

    return {
        "success": True,
        "message": "All employees checked out",
        "timestamp": datetime.utcnow().isoformat(),
    }
