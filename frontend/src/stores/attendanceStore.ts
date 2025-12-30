import { create } from 'zustand'

interface Employee {
  id: string
  employee_id: string
  name: string
  email?: string
  phone?: string
  department?: string
  position?: string
  is_active: boolean
  is_enrolled: boolean
}

interface AttendanceRecord {
  id: string
  employee_id: string
  employee_name?: string
  check_in_time: string
  check_out_time?: string
  confidence: number
  liveness_score: number
  status: string
}

interface RecognitionResult {
  face_id: string
  employee_id?: string
  employee_name?: string
  similarity: number
  is_recognized: boolean
  is_real: boolean
  liveness_score: number
  attendance_action?: string
}

interface AttendanceState {
  // Recognition
  isRecognizing: boolean
  lastRecognition: RecognitionResult | null
  recognitionError: string | null

  // Employees
  employees: Employee[]
  selectedEmployee: Employee | null

  // Attendance
  todayAttendance: AttendanceRecord[]
  checkedInEmployees: string[]

  // Enrollment
  isEnrolling: boolean
  enrollmentSession: {
    session_id: string
    employee_id: string
    angles_captured: string[]
    angles_required: string[]
  } | null

  // Stats
  stats: {
    total_employees: number
    checked_in: number
    today_check_ins: number
  } | null

  // Actions
  setRecognizing: (recognizing: boolean) => void
  setLastRecognition: (result: RecognitionResult | null) => void
  setRecognitionError: (error: string | null) => void
  setEmployees: (employees: Employee[]) => void
  setSelectedEmployee: (employee: Employee | null) => void
  setTodayAttendance: (records: AttendanceRecord[]) => void
  setCheckedInEmployees: (employees: string[]) => void
  setEnrolling: (enrolling: boolean) => void
  setEnrollmentSession: (session: AttendanceState['enrollmentSession']) => void
  setStats: (stats: AttendanceState['stats']) => void
  reset: () => void
}

const initialState = {
  isRecognizing: false,
  lastRecognition: null,
  recognitionError: null,
  employees: [],
  selectedEmployee: null,
  todayAttendance: [],
  checkedInEmployees: [],
  isEnrolling: false,
  enrollmentSession: null,
  stats: null,
}

export const useAttendanceStore = create<AttendanceState>((set) => ({
  ...initialState,

  setRecognizing: (recognizing) => set({ isRecognizing: recognizing }),

  setLastRecognition: (result) => set({ lastRecognition: result }),

  setRecognitionError: (error) => set({ recognitionError: error }),

  setEmployees: (employees) => set({ employees }),

  setSelectedEmployee: (employee) => set({ selectedEmployee: employee }),

  setTodayAttendance: (records) => set({ todayAttendance: records }),

  setCheckedInEmployees: (employees) => set({ checkedInEmployees: employees }),

  setEnrolling: (enrolling) => set({ isEnrolling: enrolling }),

  setEnrollmentSession: (session) => set({ enrollmentSession: session }),

  setStats: (stats) => set({ stats }),

  reset: () => set(initialState),
}))
