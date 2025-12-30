import { useState, useRef, useCallback, useEffect } from 'react'
import Webcam from 'react-webcam'
import { Camera, CheckCircle, XCircle, AlertTriangle, RefreshCw } from 'lucide-react'
import { clsx } from 'clsx'
import { useAttendanceStore } from '../stores/attendanceStore'

interface RecognitionResult {
  face_id: string
  bbox: { x1: number; y1: number; x2: number; y2: number }
  employee_id?: string
  similarity: number
  is_recognized: boolean
  is_real: boolean
  liveness_score: number
  attendance_action?: string
}

export default function Recognition() {
  const webcamRef = useRef<Webcam>(null)
  const [isCapturing, setIsCapturing] = useState(false)
  const [results, setResults] = useState<RecognitionResult[]>([])
  const [error, setError] = useState<string | null>(null)
  const [autoCapture, setAutoCapture] = useState(false)

  const { setLastRecognition, lastRecognition } = useAttendanceStore()

  const capture = useCallback(async () => {
    if (!webcamRef.current) return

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
      const res = await fetch('/api/recognize', {
        method: 'POST',
        body: formData,
      })

      if (!res.ok) {
        throw new Error('Recognition failed')
      }

      const data = await res.json()
      setResults(data.faces || [])

      // Update store with first recognized face
      const recognized = data.faces?.find((f: RecognitionResult) => f.is_recognized)
      if (recognized) {
        setLastRecognition(recognized)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Recognition failed')
    } finally {
      setIsCapturing(false)
    }
  }, [setLastRecognition])

  // Auto-capture every 2 seconds
  useEffect(() => {
    if (!autoCapture) return

    const interval = setInterval(() => {
      if (!isCapturing) {
        capture()
      }
    }, 2000)

    return () => clearInterval(interval)
  }, [autoCapture, isCapturing, capture])

  const getStatusIcon = (result: RecognitionResult) => {
    if (!result.is_real) {
      return <AlertTriangle className="text-red-500" size={24} />
    }
    if (result.is_recognized) {
      return <CheckCircle className="text-green-500" size={24} />
    }
    return <XCircle className="text-yellow-500" size={24} />
  }

  const getStatusText = (result: RecognitionResult) => {
    if (!result.is_real) return 'Spoof Detected'
    if (result.is_recognized) return 'Recognized'
    return 'Unknown'
  }

  const getActionText = (action?: string) => {
    switch (action) {
      case 'check_in': return 'Checked In'
      case 'check_out': return 'Checked Out'
      case 'duplicate': return 'Already Recorded'
      default: return null
    }
  }

  return (
    <div className="h-full flex flex-col gap-4">
      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-bold">Face Recognition</h2>
        <div className="flex items-center gap-4">
          <label className="flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={autoCapture}
              onChange={(e) => setAutoCapture(e.target.checked)}
              className="w-4 h-4"
            />
            <span className="text-sm">Auto Capture</span>
          </label>
        </div>
      </div>

      <div className="flex-1 flex gap-4">
        {/* Webcam */}
        <div className="flex-1 bg-gray-800 rounded-lg overflow-hidden relative">
          <Webcam
            ref={webcamRef}
            audio={false}
            screenshotFormat="image/jpeg"
            className="w-full h-full object-contain"
            videoConstraints={{
              width: 640,
              height: 480,
              facingMode: 'user',
            }}
          />

          {/* Capture button */}
          <div className="absolute bottom-4 left-1/2 -translate-x-1/2 flex gap-4">
            <button
              onClick={capture}
              disabled={isCapturing}
              className={clsx(
                'p-4 rounded-full transition-colors',
                isCapturing
                  ? 'bg-gray-600 cursor-not-allowed'
                  : 'bg-primary-600 hover:bg-primary-700'
              )}
            >
              {isCapturing ? (
                <RefreshCw className="animate-spin" size={32} />
              ) : (
                <Camera size={32} />
              )}
            </button>
          </div>

          {/* Auto capture indicator */}
          {autoCapture && (
            <div className="absolute top-4 right-4 flex items-center gap-2 bg-black/50 rounded-full px-3 py-1">
              <div className="w-2 h-2 bg-red-500 rounded-full animate-pulse" />
              <span className="text-sm">Auto</span>
            </div>
          )}
        </div>

        {/* Results sidebar */}
        <div className="w-80 flex flex-col gap-4">
          {/* Error */}
          {error && (
            <div className="bg-red-900/50 border border-red-500 rounded-lg p-4">
              <p className="text-red-400">{error}</p>
            </div>
          )}

          {/* Results */}
          <div className="bg-gray-800 rounded-lg p-4 flex-1 overflow-auto">
            <h3 className="text-lg font-semibold mb-4">Results</h3>

            {results.length === 0 ? (
              <p className="text-gray-400 text-center py-8">
                No faces detected yet
              </p>
            ) : (
              <div className="space-y-4">
                {results.map((result) => (
                  <div
                    key={result.face_id}
                    className={clsx(
                      'p-4 rounded-lg border',
                      result.is_real && result.is_recognized
                        ? 'bg-green-900/20 border-green-500/50'
                        : !result.is_real
                        ? 'bg-red-900/20 border-red-500/50'
                        : 'bg-yellow-900/20 border-yellow-500/50'
                    )}
                  >
                    <div className="flex items-center gap-3 mb-3">
                      {getStatusIcon(result)}
                      <div>
                        <p className="font-semibold">{getStatusText(result)}</p>
                        {result.employee_id && (
                          <p className="text-sm text-gray-400">
                            ID: {result.employee_id}
                          </p>
                        )}
                      </div>
                    </div>

                    <div className="grid grid-cols-2 gap-2 text-sm">
                      <div>
                        <span className="text-gray-400">Similarity:</span>
                        <span className="ml-2">{(result.similarity * 100).toFixed(1)}%</span>
                      </div>
                      <div>
                        <span className="text-gray-400">Liveness:</span>
                        <span className="ml-2">{(result.liveness_score * 100).toFixed(1)}%</span>
                      </div>
                    </div>

                    {result.attendance_action && (
                      <div className="mt-3 pt-3 border-t border-gray-700">
                        <span className={clsx(
                          'px-2 py-1 rounded text-sm',
                          result.attendance_action === 'check_in' && 'bg-green-600',
                          result.attendance_action === 'check_out' && 'bg-blue-600',
                          result.attendance_action === 'duplicate' && 'bg-gray-600',
                        )}>
                          {getActionText(result.attendance_action)}
                        </span>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Last recognition */}
          {lastRecognition && (
            <div className="bg-gray-800 rounded-lg p-4">
              <h4 className="text-sm text-gray-400 mb-2">Last Recognition</h4>
              <p className="font-semibold">{lastRecognition.employee_id || 'Unknown'}</p>
              <p className="text-sm text-gray-400">
                {new Date().toLocaleTimeString()}
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
