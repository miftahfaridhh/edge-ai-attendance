"""
Attendance tracking and state management.

Handles check-in/out logic and prevents duplicate entries.
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass, field
from enum import Enum
import threading

logger = logging.getLogger(__name__)


class AttendanceAction(Enum):
    """Attendance action type."""
    CHECK_IN = "check_in"
    CHECK_OUT = "check_out"
    DUPLICATE = "duplicate"
    UNKNOWN = "unknown"


@dataclass
class AttendanceEvent:
    """Attendance event record."""
    employee_id: str
    action: AttendanceAction
    timestamp: datetime
    confidence: float
    liveness_score: float
    face_id: Optional[str] = None

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "employee_id": self.employee_id,
            "action": self.action.value,
            "timestamp": self.timestamp.isoformat(),
            "confidence": round(self.confidence, 4),
            "liveness_score": round(self.liveness_score, 4),
            "face_id": self.face_id,
        }


@dataclass
class EmployeeState:
    """Employee attendance state."""
    employee_id: str
    is_checked_in: bool = False
    last_check_in: Optional[datetime] = None
    last_check_out: Optional[datetime] = None
    last_seen: Optional[datetime] = None
    total_check_ins_today: int = 0

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "employee_id": self.employee_id,
            "is_checked_in": self.is_checked_in,
            "last_check_in": self.last_check_in.isoformat() if self.last_check_in else None,
            "last_check_out": self.last_check_out.isoformat() if self.last_check_out else None,
            "last_seen": self.last_seen.isoformat() if self.last_seen else None,
            "total_check_ins_today": self.total_check_ins_today,
        }


class AttendanceTracker:
    """
    Attendance tracking with cooldown and state management.

    Features:
    - Cooldown period to prevent duplicate scans
    - Auto check-in/out based on time of day
    - State persistence (optional)
    - Event callbacks for notifications
    """

    def __init__(
        self,
        cooldown_seconds: int = 30,
        auto_checkout_hours: int = 8,
        work_start_hour: int = 6,
        work_end_hour: int = 18,
    ):
        """
        Initialize attendance tracker.

        Args:
            cooldown_seconds: Minimum seconds between scans for same person
            auto_checkout_hours: Hours after check-in to auto checkout
            work_start_hour: Start of work day (for auto check-in)
            work_end_hour: End of work day (for auto check-out)
        """
        self.cooldown_seconds = cooldown_seconds
        self.auto_checkout_hours = auto_checkout_hours
        self.work_start_hour = work_start_hour
        self.work_end_hour = work_end_hour

        # State
        self._employee_states: Dict[str, EmployeeState] = {}
        self._events: List[AttendanceEvent] = []
        self._lock = threading.RLock()

        # Callbacks
        self._event_callbacks: List[callable] = []

    def register_callback(self, callback: callable):
        """Register callback for attendance events."""
        self._event_callbacks.append(callback)

    def _notify_event(self, event: AttendanceEvent):
        """Notify all registered callbacks of an event."""
        for callback in self._event_callbacks:
            try:
                callback(event)
            except Exception as e:
                logger.error(f"Callback error: {e}")

    def _get_or_create_state(self, employee_id: str) -> EmployeeState:
        """Get or create employee state."""
        if employee_id not in self._employee_states:
            self._employee_states[employee_id] = EmployeeState(employee_id=employee_id)
        return self._employee_states[employee_id]

    def _is_in_cooldown(self, state: EmployeeState, now: datetime) -> bool:
        """Check if employee is in cooldown period."""
        if state.last_seen is None:
            return False

        elapsed = (now - state.last_seen).total_seconds()
        return elapsed < self.cooldown_seconds

    def _determine_action(
        self,
        state: EmployeeState,
        now: datetime,
    ) -> AttendanceAction:
        """
        Determine attendance action based on state and time.

        Args:
            state: Employee state
            now: Current timestamp

        Returns:
            AttendanceAction
        """
        hour = now.hour

        # Check if within work hours
        if hour < self.work_start_hour or hour >= self.work_end_hour:
            # Outside work hours - determine based on state
            if state.is_checked_in:
                return AttendanceAction.CHECK_OUT
            return AttendanceAction.CHECK_IN

        # During work hours
        if not state.is_checked_in:
            # Not checked in yet - check in
            return AttendanceAction.CHECK_IN
        else:
            # Already checked in
            if state.last_check_in:
                # Check if should auto-checkout (long time since check-in)
                hours_since_checkin = (now - state.last_check_in).total_seconds() / 3600
                if hours_since_checkin >= self.auto_checkout_hours:
                    return AttendanceAction.CHECK_OUT

            # Still within normal work period
            return AttendanceAction.DUPLICATE

    def process_recognition(
        self,
        employee_id: str,
        confidence: float,
        liveness_score: float,
        face_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> AttendanceEvent:
        """
        Process a face recognition event.

        Args:
            employee_id: Recognized employee ID
            confidence: Recognition confidence
            liveness_score: Anti-spoofing liveness score
            face_id: Optional face identifier
            timestamp: Optional timestamp (defaults to now)

        Returns:
            AttendanceEvent with action taken
        """
        now = timestamp or datetime.now()

        with self._lock:
            state = self._get_or_create_state(employee_id)

            # Check cooldown
            if self._is_in_cooldown(state, now):
                event = AttendanceEvent(
                    employee_id=employee_id,
                    action=AttendanceAction.DUPLICATE,
                    timestamp=now,
                    confidence=confidence,
                    liveness_score=liveness_score,
                    face_id=face_id,
                )
                state.last_seen = now
                return event

            # Determine action
            action = self._determine_action(state, now)

            # Update state
            state.last_seen = now

            if action == AttendanceAction.CHECK_IN:
                state.is_checked_in = True
                state.last_check_in = now
                state.total_check_ins_today += 1
                logger.info(f"Employee {employee_id} checked in at {now}")

            elif action == AttendanceAction.CHECK_OUT:
                state.is_checked_in = False
                state.last_check_out = now
                logger.info(f"Employee {employee_id} checked out at {now}")

            # Create event
            event = AttendanceEvent(
                employee_id=employee_id,
                action=action,
                timestamp=now,
                confidence=confidence,
                liveness_score=liveness_score,
                face_id=face_id,
            )

            # Store event (except duplicates)
            if action != AttendanceAction.DUPLICATE:
                self._events.append(event)
                self._notify_event(event)

            return event

    def get_employee_state(self, employee_id: str) -> Optional[EmployeeState]:
        """Get current state for employee."""
        with self._lock:
            return self._employee_states.get(employee_id)

    def get_all_states(self) -> List[EmployeeState]:
        """Get all employee states."""
        with self._lock:
            return list(self._employee_states.values())

    def get_checked_in_employees(self) -> List[str]:
        """Get list of currently checked-in employees."""
        with self._lock:
            return [
                eid for eid, state in self._employee_states.items()
                if state.is_checked_in
            ]

    def get_events_today(self) -> List[AttendanceEvent]:
        """Get today's attendance events."""
        today = datetime.now().date()
        with self._lock:
            return [
                e for e in self._events
                if e.timestamp.date() == today
            ]

    def get_events_for_employee(
        self,
        employee_id: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> List[AttendanceEvent]:
        """Get attendance events for an employee."""
        with self._lock:
            events = [e for e in self._events if e.employee_id == employee_id]

            if start_date:
                events = [e for e in events if e.timestamp >= start_date]
            if end_date:
                events = [e for e in events if e.timestamp <= end_date]

            return events

    def reset_daily_counters(self):
        """Reset daily counters (call at midnight)."""
        with self._lock:
            for state in self._employee_states.values():
                state.total_check_ins_today = 0

    def force_checkout_all(self):
        """Force checkout all employees (end of day)."""
        now = datetime.now()
        with self._lock:
            for employee_id, state in self._employee_states.items():
                if state.is_checked_in:
                    state.is_checked_in = False
                    state.last_check_out = now

                    event = AttendanceEvent(
                        employee_id=employee_id,
                        action=AttendanceAction.CHECK_OUT,
                        timestamp=now,
                        confidence=1.0,
                        liveness_score=1.0,
                    )
                    self._events.append(event)
                    self._notify_event(event)

    def get_statistics(self) -> Dict:
        """Get attendance statistics."""
        today = datetime.now().date()
        today_events = [e for e in self._events if e.timestamp.date() == today]

        check_ins = [e for e in today_events if e.action == AttendanceAction.CHECK_IN]
        check_outs = [e for e in today_events if e.action == AttendanceAction.CHECK_OUT]

        return {
            "total_employees": len(self._employee_states),
            "checked_in": len(self.get_checked_in_employees()),
            "today_check_ins": len(check_ins),
            "today_check_outs": len(check_outs),
            "total_events_today": len(today_events),
        }

    def clear_events(self, before_date: Optional[datetime] = None):
        """Clear events before a date (or all if not specified)."""
        with self._lock:
            if before_date:
                self._events = [e for e in self._events if e.timestamp >= before_date]
            else:
                self._events.clear()
