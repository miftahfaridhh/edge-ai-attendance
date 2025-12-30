"""Employee API routes."""

import logging
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query

from src.api.schemas import (
    EmployeeCreate,
    EmployeeUpdate,
    EmployeeResponse,
    EmployeeListResponse,
    EmployeeStats,
)
from src.api.deps import get_db_session
from database import EmployeeRepository

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/employees", tags=["employees"])


@router.post("", response_model=EmployeeResponse, status_code=201)
async def create_employee(
    employee: EmployeeCreate,
    db = Depends(get_db_session),
):
    """Create a new employee."""
    repo = EmployeeRepository(db)

    # Check if employee_id already exists
    existing = await repo.get_by_employee_id(employee.employee_id)
    if existing:
        raise HTTPException(
            status_code=400,
            detail=f"Employee with ID '{employee.employee_id}' already exists"
        )

    created = await repo.create(
        employee_id=employee.employee_id,
        name=employee.name,
        email=employee.email,
        phone=employee.phone,
        department=employee.department,
        position=employee.position,
    )

    return EmployeeResponse.model_validate(created)


@router.get("", response_model=EmployeeListResponse)
async def list_employees(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    active_only: bool = Query(True),
    db = Depends(get_db_session),
):
    """List all employees with pagination."""
    repo = EmployeeRepository(db)

    employees = await repo.get_all(skip=skip, limit=limit, active_only=active_only)
    total = await repo.count(active_only=active_only)

    return EmployeeListResponse(
        items=[EmployeeResponse.model_validate(e) for e in employees],
        total=total,
        skip=skip,
        limit=limit,
    )


@router.get("/search")
async def search_employees(
    q: str = Query(..., min_length=1, description="Search query"),
    limit: int = Query(20, ge=1, le=100),
    db = Depends(get_db_session),
):
    """Search employees by name, employee_id, or email."""
    repo = EmployeeRepository(db)
    results = await repo.search(q, limit=limit)

    return {
        "query": q,
        "results": [EmployeeResponse.model_validate(e) for e in results],
        "count": len(results),
    }


@router.get("/enrolled")
async def list_enrolled_employees(db = Depends(get_db_session)):
    """List all enrolled employees."""
    repo = EmployeeRepository(db)
    employees = await repo.get_enrolled()

    return {
        "items": [EmployeeResponse.model_validate(e) for e in employees],
        "count": len(employees),
    }


@router.get("/stats", response_model=EmployeeStats)
async def get_employee_stats(db = Depends(get_db_session)):
    """Get employee statistics."""
    repo = EmployeeRepository(db)

    total = await repo.count(active_only=False)
    active = await repo.count(active_only=True)
    enrolled = len(await repo.get_enrolled())

    return EmployeeStats(
        total_employees=total,
        active_employees=active,
        enrolled_employees=enrolled,
    )


@router.get("/{employee_id}", response_model=EmployeeResponse)
async def get_employee(
    employee_id: str,
    db = Depends(get_db_session),
):
    """Get employee by employee_id."""
    repo = EmployeeRepository(db)
    employee = await repo.get_by_employee_id(employee_id)

    if not employee:
        raise HTTPException(status_code=404, detail="Employee not found")

    return EmployeeResponse.model_validate(employee)


@router.put("/{employee_id}", response_model=EmployeeResponse)
async def update_employee(
    employee_id: str,
    update: EmployeeUpdate,
    db = Depends(get_db_session),
):
    """Update employee."""
    repo = EmployeeRepository(db)
    employee = await repo.get_by_employee_id(employee_id)

    if not employee:
        raise HTTPException(status_code=404, detail="Employee not found")

    # Only update provided fields
    update_data = update.model_dump(exclude_unset=True)
    if not update_data:
        return EmployeeResponse.model_validate(employee)

    updated = await repo.update(employee.id, **update_data)
    return EmployeeResponse.model_validate(updated)


@router.delete("/{employee_id}")
async def delete_employee(
    employee_id: str,
    hard_delete: bool = Query(False, description="Permanently delete (not just deactivate)"),
    db = Depends(get_db_session),
):
    """Delete or deactivate employee."""
    repo = EmployeeRepository(db)
    employee = await repo.get_by_employee_id(employee_id)

    if not employee:
        raise HTTPException(status_code=404, detail="Employee not found")

    if hard_delete:
        await repo.delete(employee.id)
        return {"success": True, "message": "Employee permanently deleted"}
    else:
        await repo.update(employee.id, is_active=False)
        return {"success": True, "message": "Employee deactivated"}
