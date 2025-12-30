"""
Database repository classes.

Provides async CRUD operations for all models.
"""

import pickle
from datetime import datetime, date
from typing import List, Optional, Tuple
from uuid import UUID

import numpy as np
from sqlalchemy import select, update, delete, func, and_, or_
from sqlalchemy.ext.asyncio import AsyncSession

from .models import Employee, FaceEmbedding, Attendance, AuditLog


class EmployeeRepository:
    """Employee CRUD operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(
        self,
        employee_id: str,
        name: str,
        email: Optional[str] = None,
        phone: Optional[str] = None,
        department: Optional[str] = None,
        position: Optional[str] = None,
    ) -> Employee:
        """Create new employee."""
        employee = Employee(
            employee_id=employee_id,
            name=name,
            email=email,
            phone=phone,
            department=department,
            position=position,
        )
        self.session.add(employee)
        await self.session.commit()
        await self.session.refresh(employee)
        return employee

    async def get_by_id(self, id: UUID) -> Optional[Employee]:
        """Get employee by UUID."""
        result = await self.session.execute(
            select(Employee).where(Employee.id == id)
        )
        return result.scalar_one_or_none()

    async def get_by_employee_id(self, employee_id: str) -> Optional[Employee]:
        """Get employee by employee_id."""
        result = await self.session.execute(
            select(Employee).where(Employee.employee_id == employee_id)
        )
        return result.scalar_one_or_none()

    async def get_all(
        self,
        skip: int = 0,
        limit: int = 100,
        active_only: bool = True,
    ) -> List[Employee]:
        """Get all employees with pagination."""
        query = select(Employee)
        if active_only:
            query = query.where(Employee.is_active == True)
        query = query.offset(skip).limit(limit).order_by(Employee.name)

        result = await self.session.execute(query)
        return list(result.scalars().all())

    async def get_enrolled(self) -> List[Employee]:
        """Get all enrolled employees."""
        result = await self.session.execute(
            select(Employee).where(
                and_(Employee.is_active == True, Employee.is_enrolled == True)
            )
        )
        return list(result.scalars().all())

    async def update(
        self,
        id: UUID,
        **kwargs,
    ) -> Optional[Employee]:
        """Update employee."""
        await self.session.execute(
            update(Employee).where(Employee.id == id).values(**kwargs)
        )
        await self.session.commit()
        return await self.get_by_id(id)

    async def delete(self, id: UUID) -> bool:
        """Delete employee."""
        result = await self.session.execute(
            delete(Employee).where(Employee.id == id)
        )
        await self.session.commit()
        return result.rowcount > 0

    async def count(self, active_only: bool = True) -> int:
        """Count employees."""
        query = select(func.count(Employee.id))
        if active_only:
            query = query.where(Employee.is_active == True)
        result = await self.session.execute(query)
        return result.scalar() or 0

    async def search(
        self,
        query: str,
        limit: int = 20,
    ) -> List[Employee]:
        """Search employees by name or employee_id."""
        search_pattern = f"%{query}%"
        result = await self.session.execute(
            select(Employee).where(
                or_(
                    Employee.name.ilike(search_pattern),
                    Employee.employee_id.ilike(search_pattern),
                    Employee.email.ilike(search_pattern),
                )
            ).limit(limit)
        )
        return list(result.scalars().all())


class FaceEmbeddingRepository:
    """Face embedding CRUD operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(
        self,
        employee_id: UUID,
        embedding: np.ndarray,
        angle: str = "front",
        quality_score: float = 1.0,
        image_hash: Optional[str] = None,
    ) -> FaceEmbedding:
        """Create new face embedding."""
        # Serialize embedding
        embedding_bytes = pickle.dumps(embedding)

        face_embedding = FaceEmbedding(
            employee_id=employee_id,
            embedding=embedding_bytes,
            embedding_size=len(embedding),
            angle=angle,
            quality_score=quality_score,
            image_hash=image_hash,
        )
        self.session.add(face_embedding)
        await self.session.commit()
        await self.session.refresh(face_embedding)
        return face_embedding

    async def get_by_employee(self, employee_id: UUID) -> List[FaceEmbedding]:
        """Get all embeddings for employee."""
        result = await self.session.execute(
            select(FaceEmbedding).where(FaceEmbedding.employee_id == employee_id)
        )
        return list(result.scalars().all())

    async def get_all_embeddings(self) -> List[Tuple[str, np.ndarray]]:
        """
        Get all embeddings with employee_ids.

        Returns:
            List of (employee_id, embedding) tuples
        """
        result = await self.session.execute(
            select(FaceEmbedding, Employee.employee_id)
            .join(Employee)
            .where(Employee.is_active == True)
        )

        embeddings = []
        for face_emb, emp_id in result.all():
            embedding = pickle.loads(face_emb.embedding)
            embeddings.append((emp_id, embedding))

        return embeddings

    async def delete_by_employee(self, employee_id: UUID) -> int:
        """Delete all embeddings for employee."""
        result = await self.session.execute(
            delete(FaceEmbedding).where(FaceEmbedding.employee_id == employee_id)
        )
        await self.session.commit()
        return result.rowcount

    async def count_by_employee(self, employee_id: UUID) -> int:
        """Count embeddings for employee."""
        result = await self.session.execute(
            select(func.count(FaceEmbedding.id))
            .where(FaceEmbedding.employee_id == employee_id)
        )
        return result.scalar() or 0


class AttendanceRepository:
    """Attendance CRUD operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_check_in(
        self,
        employee_id: UUID,
        confidence: float = 0.0,
        liveness_score: float = 0.0,
        device_id: Optional[str] = None,
        location: Optional[str] = None,
    ) -> Attendance:
        """Create check-in record."""
        attendance = Attendance(
            employee_id=employee_id,
            check_in_time=datetime.utcnow(),
            confidence=confidence,
            liveness_score=liveness_score,
            device_id=device_id,
            location=location,
        )
        self.session.add(attendance)
        await self.session.commit()
        await self.session.refresh(attendance)
        return attendance

    async def update_check_out(
        self,
        id: UUID,
        check_out_time: Optional[datetime] = None,
    ) -> Optional[Attendance]:
        """Update check-out time."""
        check_out = check_out_time or datetime.utcnow()
        await self.session.execute(
            update(Attendance)
            .where(Attendance.id == id)
            .values(check_out_time=check_out)
        )
        await self.session.commit()

        result = await self.session.execute(
            select(Attendance).where(Attendance.id == id)
        )
        return result.scalar_one_or_none()

    async def get_today_by_employee(self, employee_id: UUID) -> List[Attendance]:
        """Get today's attendance for employee."""
        today_start = datetime.combine(date.today(), datetime.min.time())
        today_end = datetime.combine(date.today(), datetime.max.time())

        result = await self.session.execute(
            select(Attendance)
            .where(
                and_(
                    Attendance.employee_id == employee_id,
                    Attendance.check_in_time >= today_start,
                    Attendance.check_in_time <= today_end,
                )
            )
            .order_by(Attendance.check_in_time.desc())
        )
        return list(result.scalars().all())

    async def get_latest_by_employee(self, employee_id: UUID) -> Optional[Attendance]:
        """Get latest attendance record for employee."""
        result = await self.session.execute(
            select(Attendance)
            .where(Attendance.employee_id == employee_id)
            .order_by(Attendance.check_in_time.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_by_date_range(
        self,
        start_date: datetime,
        end_date: datetime,
        employee_id: Optional[UUID] = None,
        skip: int = 0,
        limit: int = 100,
    ) -> List[Attendance]:
        """Get attendance records by date range."""
        query = select(Attendance).where(
            and_(
                Attendance.check_in_time >= start_date,
                Attendance.check_in_time <= end_date,
            )
        )

        if employee_id:
            query = query.where(Attendance.employee_id == employee_id)

        query = query.offset(skip).limit(limit).order_by(Attendance.check_in_time.desc())

        result = await self.session.execute(query)
        return list(result.scalars().all())

    async def get_today_summary(self) -> dict:
        """Get today's attendance summary."""
        today_start = datetime.combine(date.today(), datetime.min.time())
        today_end = datetime.combine(date.today(), datetime.max.time())

        # Count check-ins
        check_in_count = await self.session.execute(
            select(func.count(func.distinct(Attendance.employee_id)))
            .where(
                and_(
                    Attendance.check_in_time >= today_start,
                    Attendance.check_in_time <= today_end,
                )
            )
        )

        # Count check-outs
        check_out_count = await self.session.execute(
            select(func.count(Attendance.id))
            .where(
                and_(
                    Attendance.check_in_time >= today_start,
                    Attendance.check_in_time <= today_end,
                    Attendance.check_out_time.isnot(None),
                )
            )
        )

        return {
            "date": date.today().isoformat(),
            "unique_check_ins": check_in_count.scalar() or 0,
            "check_outs": check_out_count.scalar() or 0,
        }


class AuditLogRepository:
    """Audit log operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def log(
        self,
        event_type: str,
        event_data: Optional[str] = None,
        actor_id: Optional[str] = None,
        actor_type: str = "system",
        target_type: Optional[str] = None,
        target_id: Optional[str] = None,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> AuditLog:
        """Create audit log entry."""
        log = AuditLog(
            event_type=event_type,
            event_data=event_data,
            actor_id=actor_id,
            actor_type=actor_type,
            target_type=target_type,
            target_id=target_id,
            ip_address=ip_address,
            user_agent=user_agent,
        )
        self.session.add(log)
        await self.session.commit()
        await self.session.refresh(log)
        return log

    async def get_recent(
        self,
        limit: int = 100,
        event_type: Optional[str] = None,
    ) -> List[AuditLog]:
        """Get recent audit logs."""
        query = select(AuditLog)

        if event_type:
            query = query.where(AuditLog.event_type == event_type)

        query = query.order_by(AuditLog.created_at.desc()).limit(limit)

        result = await self.session.execute(query)
        return list(result.scalars().all())
