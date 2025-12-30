import { useState, useRef, useCallback } from 'react'
import Webcam from 'react-webcam'
import { Camera, CheckCircle, XCircle, RotateCcw, User, ChevronRight, ChevronLeft } from 'lucide-react'
import { clsx } from 'clsx'
import { useAttendanceStore } from '../stores/attendanceStore'

interface EnrollmentStep {
  angle: string
  label: string
  instruction: string
}

const ENROLLMENT_STEPS: EnrollmentStep[] = [
  { angle: 'front', label: 'Front', instruction: 'Look directly at the camera' },
  { angle: 'left', label: 'Left', instruction: 'Turn your head slightly to the left' },
  { angle: 'right', label: 'Right', instruction: 'Turn your head slightly to the right' },
  { angle: 'up', label: 'Up', instruction: 'Tilt your head slightly upward' },
  { angle: 'down', label: 'Down', instruction: 'Tilt your head slightly downward' },
]

interface NewEmployeeForm {
  employee_id: string
  name: string
  email: string
  phone: string
  department: string
  position: string
}

export default function Enrollment() {
  const webcamRef = useRef<Webcam>(null)
  const [step, setStep] = useState<'form' | 'capture' | 'complete'>('form')
  const [currentAngleIndex, setCurrentAngleIndex] = useState(0)
  const [capturedAngles, setCapturedAngles] = useState<string[]>([])
  const [isCapturing, setIsCapturing] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [sessionId, setSessionId] = useState<string | null>(null)

  const [form, setForm] = useState<NewEmployeeForm>({
    employee_id: '',
    name: '',
    email: '',
    phone: '',
    department: '',
    position: '',
  })

  const { enrollmentSession, setEnrollmentSession } = useAttendanceStore()

  const handleFormChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setForm({ ...form, [e.target.name]: e.target.value })
  }

  const startEnrollment = async () => {
    if (!form.employee_id || !form.name) {
      setError('Employee ID and Name are required')
      return
    }

    setError(null)
    setIsCapturing(true)

    try {
      // Create employee first
      const createRes = await fetch('/api/employees', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(form),
      })

      if (!createRes.ok) {
        const data = await createRes.json()
        throw new Error(data.detail || 'Failed to create employee')
      }

      // Start enrollment session
      const enrollRes = await fetch(`/api/enrollment/start?employee_id=${form.employee_id}`, {
        method: 'POST',
      })

      if (!enrollRes.ok) {
        throw new Error('Failed to start enrollment session')
      }

      const data = await enrollRes.json()
      setSessionId(data.session_id)
      setEnrollmentSession({
        session_id: data.session_id,
        employee_id: form.employee_id,
        angles_captured: [],
        angles_required: data.angles_required,
      })
      setStep('capture')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start enrollment')
    } finally {
      setIsCapturing(false)
    }
  }

  const captureAngle = useCallback(async () => {
    if (!webcamRef.current || !sessionId) return

    const currentStep = ENROLLMENT_STEPS[currentAngleIndex]
    setIsCapturing(true)
    setError(null)

    try {
      const imageSrc = webcamRef.current.getScreenshot()
      if (!imageSrc) {
        throw new Error('Failed to capture image')
      }

      // Convert base64 to blob
      const response = await fetch(imageSrc)
      const blob = await response.blob()

      // Create form data
      const formData = new FormData()
      formData.append('file', blob, 'capture.jpg')

      // Send to API
      const res = await fetch(
        `/api/enrollment/capture?session_id=${sessionId}&angle=${currentStep.angle}`,
        {
          method: 'POST',
          body: formData,
        }
      )

      if (!res.ok) {
        const data = await res.json()
        throw new Error(data.detail || 'Failed to capture angle')
      }

      const data = await res.json()

      // Update captured angles
      const newCapturedAngles = [...capturedAngles, currentStep.angle]
      setCapturedAngles(newCapturedAngles)

      // Update store
      if (enrollmentSession) {
        setEnrollmentSession({
          ...enrollmentSession,
          angles_captured: newCapturedAngles,
        })
      }

      // Check if all angles captured
      if (data.is_complete) {
        // Finalize enrollment
        const finalizeRes = await fetch(`/api/enrollment/finalize?session_id=${sessionId}`, {
          method: 'POST',
        })

        if (!finalizeRes.ok) {
          throw new Error('Failed to finalize enrollment')
        }

        setStep('complete')
      } else {
        // Move to next angle
        setCurrentAngleIndex(currentAngleIndex + 1)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Capture failed')
    } finally {
      setIsCapturing(false)
    }
  }, [sessionId, currentAngleIndex, capturedAngles, enrollmentSession, setEnrollmentSession])

  const resetEnrollment = () => {
    setStep('form')
    setCurrentAngleIndex(0)
    setCapturedAngles([])
    setSessionId(null)
    setEnrollmentSession(null)
    setError(null)
    setForm({
      employee_id: '',
      name: '',
      email: '',
      phone: '',
      department: '',
      position: '',
    })
  }

  const renderForm = () => (
    <div className="max-w-lg mx-auto">
      <div className="bg-gray-800 rounded-lg p-6">
        <div className="flex items-center gap-3 mb-6">
          <div className="w-12 h-12 rounded-full bg-primary-600 flex items-center justify-center">
            <User size={24} />
          </div>
          <div>
            <h3 className="text-lg font-semibold">New Employee</h3>
            <p className="text-sm text-gray-400">Enter employee information</p>
          </div>
        </div>

        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="block text-sm text-gray-400 mb-1">Employee ID *</label>
              <input
                type="text"
                name="employee_id"
                value={form.employee_id}
                onChange={handleFormChange}
                className="w-full px-3 py-2 bg-gray-700 rounded-lg focus:ring-2 focus:ring-primary-500 outline-none"
                placeholder="EMP001"
              />
            </div>
            <div>
              <label className="block text-sm text-gray-400 mb-1">Full Name *</label>
              <input
                type="text"
                name="name"
                value={form.name}
                onChange={handleFormChange}
                className="w-full px-3 py-2 bg-gray-700 rounded-lg focus:ring-2 focus:ring-primary-500 outline-none"
                placeholder="John Doe"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="block text-sm text-gray-400 mb-1">Email</label>
              <input
                type="email"
                name="email"
                value={form.email}
                onChange={handleFormChange}
                className="w-full px-3 py-2 bg-gray-700 rounded-lg focus:ring-2 focus:ring-primary-500 outline-none"
                placeholder="john@company.com"
              />
            </div>
            <div>
              <label className="block text-sm text-gray-400 mb-1">Phone</label>
              <input
                type="tel"
                name="phone"
                value={form.phone}
                onChange={handleFormChange}
                className="w-full px-3 py-2 bg-gray-700 rounded-lg focus:ring-2 focus:ring-primary-500 outline-none"
                placeholder="+62..."
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="block text-sm text-gray-400 mb-1">Department</label>
              <input
                type="text"
                name="department"
                value={form.department}
                onChange={handleFormChange}
                className="w-full px-3 py-2 bg-gray-700 rounded-lg focus:ring-2 focus:ring-primary-500 outline-none"
                placeholder="Engineering"
              />
            </div>
            <div>
              <label className="block text-sm text-gray-400 mb-1">Position</label>
              <input
                type="text"
                name="position"
                value={form.position}
                onChange={handleFormChange}
                className="w-full px-3 py-2 bg-gray-700 rounded-lg focus:ring-2 focus:ring-primary-500 outline-none"
                placeholder="Software Engineer"
              />
            </div>
          </div>
        </div>

        {error && (
          <div className="mt-4 p-3 bg-red-900/50 border border-red-500 rounded-lg">
            <p className="text-red-400 text-sm">{error}</p>
          </div>
        )}

        <button
          onClick={startEnrollment}
          disabled={isCapturing}
          className={clsx(
            'mt-6 w-full py-3 rounded-lg font-semibold flex items-center justify-center gap-2 transition-colors',
            isCapturing
              ? 'bg-gray-600 cursor-not-allowed'
              : 'bg-primary-600 hover:bg-primary-700'
          )}
        >
          {isCapturing ? 'Starting...' : 'Start Enrollment'}
          <ChevronRight size={20} />
        </button>
      </div>
    </div>
  )

  const renderCapture = () => {
    const currentStep = ENROLLMENT_STEPS[currentAngleIndex]
    const progress = ((currentAngleIndex) / ENROLLMENT_STEPS.length) * 100

    return (
      <div className="flex gap-6">
        {/* Webcam */}
        <div className="flex-1">
          <div className="bg-gray-800 rounded-lg overflow-hidden">
            {/* Progress bar */}
            <div className="h-1 bg-gray-700">
              <div
                className="h-full bg-primary-500 transition-all duration-300"
                style={{ width: `${progress}%` }}
              />
            </div>

            <div className="relative">
              <Webcam
                ref={webcamRef}
                audio={false}
                screenshotFormat="image/jpeg"
                className="w-full aspect-video object-cover"
                videoConstraints={{
                  width: 640,
                  height: 480,
                  facingMode: 'user',
                }}
              />

              {/* Instruction overlay */}
              <div className="absolute top-4 left-1/2 -translate-x-1/2 bg-black/70 rounded-full px-4 py-2">
                <p className="text-sm">{currentStep.instruction}</p>
              </div>

              {/* Capture button */}
              <div className="absolute bottom-4 left-1/2 -translate-x-1/2">
                <button
                  onClick={captureAngle}
                  disabled={isCapturing}
                  className={clsx(
                    'p-4 rounded-full transition-colors',
                    isCapturing
                      ? 'bg-gray-600 cursor-not-allowed'
                      : 'bg-primary-600 hover:bg-primary-700'
                  )}
                >
                  <Camera size={32} />
                </button>
              </div>
            </div>
          </div>

          {error && (
            <div className="mt-4 p-3 bg-red-900/50 border border-red-500 rounded-lg">
              <p className="text-red-400 text-sm">{error}</p>
            </div>
          )}
        </div>

        {/* Steps sidebar */}
        <div className="w-64">
          <div className="bg-gray-800 rounded-lg p-4">
            <h3 className="font-semibold mb-4">Enrollment Steps</h3>
            <div className="space-y-3">
              {ENROLLMENT_STEPS.map((stepItem, index) => {
                const isCaptured = capturedAngles.includes(stepItem.angle)
                const isCurrent = index === currentAngleIndex

                return (
                  <div
                    key={stepItem.angle}
                    className={clsx(
                      'flex items-center gap-3 p-2 rounded-lg',
                      isCurrent && 'bg-gray-700',
                      isCaptured && 'text-green-400'
                    )}
                  >
                    <div
                      className={clsx(
                        'w-6 h-6 rounded-full flex items-center justify-center text-xs',
                        isCaptured
                          ? 'bg-green-600'
                          : isCurrent
                          ? 'bg-primary-600'
                          : 'bg-gray-600'
                      )}
                    >
                      {isCaptured ? <CheckCircle size={14} /> : index + 1}
                    </div>
                    <span className={clsx(isCurrent && 'font-semibold')}>
                      {stepItem.label}
                    </span>
                  </div>
                )
              })}
            </div>

            <div className="mt-4 pt-4 border-t border-gray-700">
              <p className="text-sm text-gray-400">
                Employee: <span className="text-white">{form.name}</span>
              </p>
              <p className="text-sm text-gray-400">
                ID: <span className="text-white">{form.employee_id}</span>
              </p>
            </div>
          </div>
        </div>
      </div>
    )
  }

  const renderComplete = () => (
    <div className="max-w-lg mx-auto text-center">
      <div className="bg-gray-800 rounded-lg p-8">
        <div className="w-20 h-20 rounded-full bg-green-600 flex items-center justify-center mx-auto mb-6">
          <CheckCircle size={40} />
        </div>
        <h3 className="text-2xl font-bold mb-2">Enrollment Complete!</h3>
        <p className="text-gray-400 mb-6">
          {form.name} has been successfully enrolled in the face recognition system.
        </p>

        <div className="bg-gray-700 rounded-lg p-4 mb-6">
          <div className="grid grid-cols-2 gap-2 text-sm">
            <div className="text-gray-400">Employee ID:</div>
            <div>{form.employee_id}</div>
            <div className="text-gray-400">Name:</div>
            <div>{form.name}</div>
            <div className="text-gray-400">Department:</div>
            <div>{form.department || '-'}</div>
            <div className="text-gray-400">Angles Captured:</div>
            <div>{capturedAngles.length}</div>
          </div>
        </div>

        <button
          onClick={resetEnrollment}
          className="w-full py-3 rounded-lg font-semibold bg-primary-600 hover:bg-primary-700 transition-colors flex items-center justify-center gap-2"
        >
          <RotateCcw size={20} />
          Enroll Another Employee
        </button>
      </div>
    </div>
  )

  return (
    <div className="h-full flex flex-col">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h2 className="text-2xl font-bold">Face Enrollment</h2>
          <p className="text-gray-400">Register new employees for face recognition</p>
        </div>

        {step === 'capture' && (
          <button
            onClick={resetEnrollment}
            className="flex items-center gap-2 px-4 py-2 bg-gray-700 rounded-lg hover:bg-gray-600 transition-colors"
          >
            <ChevronLeft size={20} />
            Cancel
          </button>
        )}
      </div>

      <div className="flex-1">
        {step === 'form' && renderForm()}
        {step === 'capture' && renderCapture()}
        {step === 'complete' && renderComplete()}
      </div>
    </div>
  )
}
