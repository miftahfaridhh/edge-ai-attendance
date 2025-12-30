import { useState, useEffect } from 'react'
import { Calendar, Clock, Search, Download, RefreshCw, ChevronLeft, ChevronRight } from 'lucide-react'
import { clsx } from 'clsx'

interface AttendanceRecord {
  id: string
  employee_id: string
  employee_name?: string
  check_in_time: string
  check_out_time?: string
  duration_minutes?: number
  confidence: number
  liveness_score: number
  status: string
}

interface DateRange {
  start: string
  end: string
}

export default function Attendance() {
  const [records, setRecords] = useState<AttendanceRecord[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [search, setSearch] = useState('')
  const [selectedDate, setSelectedDate] = useState(() => {
    const today = new Date()
    return today.toISOString().split('T')[0]
  })
  const [dateRange, setDateRange] = useState<DateRange>(() => {
    const today = new Date()
    const weekAgo = new Date(today)
    weekAgo.setDate(weekAgo.getDate() - 7)
    return {
      start: weekAgo.toISOString().split('T')[0],
      end: today.toISOString().split('T')[0],
    }
  })
  const [viewMode, setViewMode] = useState<'day' | 'range'>('day')

  const fetchRecords = async () => {
    setLoading(true)
    setError(null)

    try {
      let url = '/api/attendance?'
      if (viewMode === 'day') {
        url += `date=${selectedDate}`
      } else {
        url += `start_date=${dateRange.start}&end_date=${dateRange.end}`
      }

      const res = await fetch(url)
      if (!res.ok) throw new Error('Failed to fetch attendance records')

      const data = await res.json()
      setRecords(data)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load records')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchRecords()
  }, [selectedDate, dateRange, viewMode])

  const navigateDate = (direction: 'prev' | 'next') => {
    const date = new Date(selectedDate)
    date.setDate(date.getDate() + (direction === 'next' ? 1 : -1))
    setSelectedDate(date.toISOString().split('T')[0])
  }

  const formatTime = (dateString: string) => {
    return new Date(dateString).toLocaleTimeString('en-US', {
      hour: '2-digit',
      minute: '2-digit',
    })
  }

  const formatDate = (dateString: string) => {
    return new Date(dateString).toLocaleDateString('en-US', {
      weekday: 'short',
      month: 'short',
      day: 'numeric',
    })
  }

  const formatDuration = (minutes?: number) => {
    if (!minutes) return '-'
    const hours = Math.floor(minutes / 60)
    const mins = minutes % 60
    return `${hours}h ${mins}m`
  }

  const getStatusBadge = (status: string) => {
    const styles: Record<string, string> = {
      present: 'bg-green-900/50 text-green-400',
      late: 'bg-yellow-900/50 text-yellow-400',
      early_leave: 'bg-orange-900/50 text-orange-400',
      absent: 'bg-red-900/50 text-red-400',
    }
    return styles[status] || 'bg-gray-700 text-gray-400'
  }

  const exportCSV = () => {
    const headers = ['Employee ID', 'Name', 'Date', 'Check In', 'Check Out', 'Duration', 'Status']
    const rows = filteredRecords.map((r) => [
      r.employee_id,
      r.employee_name || '',
      formatDate(r.check_in_time),
      formatTime(r.check_in_time),
      r.check_out_time ? formatTime(r.check_out_time) : '',
      formatDuration(r.duration_minutes),
      r.status,
    ])

    const csv = [headers.join(','), ...rows.map((r) => r.join(','))].join('\n')
    const blob = new Blob([csv], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `attendance-${selectedDate}.csv`
    a.click()
  }

  const filteredRecords = records.filter(
    (r) =>
      r.employee_id.toLowerCase().includes(search.toLowerCase()) ||
      r.employee_name?.toLowerCase().includes(search.toLowerCase())
  )

  // Summary stats
  const stats = {
    total: filteredRecords.length,
    present: filteredRecords.filter((r) => r.status === 'present').length,
    late: filteredRecords.filter((r) => r.status === 'late').length,
    avgDuration:
      filteredRecords.reduce((acc, r) => acc + (r.duration_minutes || 0), 0) /
        filteredRecords.length || 0,
  }

  return (
    <div className="h-full flex flex-col">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h2 className="text-2xl font-bold">Attendance Records</h2>
          <p className="text-gray-400">View and export attendance history</p>
        </div>
        <button
          onClick={exportCSV}
          className="flex items-center gap-2 px-4 py-2 bg-gray-700 rounded-lg hover:bg-gray-600 transition-colors"
        >
          <Download size={20} />
          Export CSV
        </button>
      </div>

      {/* Date Controls */}
      <div className="flex gap-4 mb-4">
        <div className="flex items-center gap-2 bg-gray-800 rounded-lg p-1">
          <button
            onClick={() => setViewMode('day')}
            className={clsx(
              'px-3 py-1 rounded text-sm transition-colors',
              viewMode === 'day' ? 'bg-primary-600' : 'hover:bg-gray-700'
            )}
          >
            Day
          </button>
          <button
            onClick={() => setViewMode('range')}
            className={clsx(
              'px-3 py-1 rounded text-sm transition-colors',
              viewMode === 'range' ? 'bg-primary-600' : 'hover:bg-gray-700'
            )}
          >
            Range
          </button>
        </div>

        {viewMode === 'day' ? (
          <div className="flex items-center gap-2">
            <button
              onClick={() => navigateDate('prev')}
              className="p-2 bg-gray-800 rounded-lg hover:bg-gray-700"
            >
              <ChevronLeft size={20} />
            </button>
            <div className="relative">
              <Calendar className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-400" size={20} />
              <input
                type="date"
                value={selectedDate}
                onChange={(e) => setSelectedDate(e.target.value)}
                className="pl-10 pr-4 py-2 bg-gray-800 rounded-lg focus:ring-2 focus:ring-primary-500 outline-none"
              />
            </div>
            <button
              onClick={() => navigateDate('next')}
              className="p-2 bg-gray-800 rounded-lg hover:bg-gray-700"
            >
              <ChevronRight size={20} />
            </button>
          </div>
        ) : (
          <div className="flex items-center gap-2">
            <input
              type="date"
              value={dateRange.start}
              onChange={(e) => setDateRange({ ...dateRange, start: e.target.value })}
              className="px-4 py-2 bg-gray-800 rounded-lg focus:ring-2 focus:ring-primary-500 outline-none"
            />
            <span className="text-gray-400">to</span>
            <input
              type="date"
              value={dateRange.end}
              onChange={(e) => setDateRange({ ...dateRange, end: e.target.value })}
              className="px-4 py-2 bg-gray-800 rounded-lg focus:ring-2 focus:ring-primary-500 outline-none"
            />
          </div>
        )}

        <div className="relative flex-1 max-w-md">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-400" size={20} />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search by employee..."
            className="w-full pl-10 pr-4 py-2 bg-gray-800 rounded-lg focus:ring-2 focus:ring-primary-500 outline-none"
          />
        </div>

        <button
          onClick={fetchRecords}
          className="p-2 bg-gray-800 rounded-lg hover:bg-gray-700 transition-colors"
        >
          <RefreshCw size={20} className={loading ? 'animate-spin' : ''} />
        </button>
      </div>

      {/* Summary Cards */}
      <div className="grid grid-cols-4 gap-4 mb-4">
        <div className="bg-gray-800 rounded-lg p-4">
          <p className="text-sm text-gray-400">Total Records</p>
          <p className="text-2xl font-bold">{stats.total}</p>
        </div>
        <div className="bg-gray-800 rounded-lg p-4">
          <p className="text-sm text-gray-400">On Time</p>
          <p className="text-2xl font-bold text-green-400">{stats.present}</p>
        </div>
        <div className="bg-gray-800 rounded-lg p-4">
          <p className="text-sm text-gray-400">Late</p>
          <p className="text-2xl font-bold text-yellow-400">{stats.late}</p>
        </div>
        <div className="bg-gray-800 rounded-lg p-4">
          <p className="text-sm text-gray-400">Avg Duration</p>
          <p className="text-2xl font-bold">{formatDuration(Math.round(stats.avgDuration))}</p>
        </div>
      </div>

      {/* Error */}
      {error && (
        <div className="mb-4 p-3 bg-red-900/50 border border-red-500 rounded-lg">
          <p className="text-red-400">{error}</p>
        </div>
      )}

      {/* Table */}
      <div className="flex-1 bg-gray-800 rounded-lg overflow-hidden">
        <div className="overflow-x-auto max-h-full">
          <table className="w-full">
            <thead className="bg-gray-700 sticky top-0">
              <tr>
                <th className="px-4 py-3 text-left text-sm font-semibold">Employee</th>
                {viewMode === 'range' && (
                  <th className="px-4 py-3 text-left text-sm font-semibold">Date</th>
                )}
                <th className="px-4 py-3 text-left text-sm font-semibold">Check In</th>
                <th className="px-4 py-3 text-left text-sm font-semibold">Check Out</th>
                <th className="px-4 py-3 text-left text-sm font-semibold">Duration</th>
                <th className="px-4 py-3 text-center text-sm font-semibold">Confidence</th>
                <th className="px-4 py-3 text-center text-sm font-semibold">Liveness</th>
                <th className="px-4 py-3 text-center text-sm font-semibold">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-700">
              {loading ? (
                <tr>
                  <td colSpan={viewMode === 'range' ? 8 : 7} className="px-4 py-8 text-center text-gray-400">
                    Loading...
                  </td>
                </tr>
              ) : filteredRecords.length === 0 ? (
                <tr>
                  <td colSpan={viewMode === 'range' ? 8 : 7} className="px-4 py-8 text-center text-gray-400">
                    No attendance records found
                  </td>
                </tr>
              ) : (
                filteredRecords.map((record) => (
                  <tr key={record.id} className="hover:bg-gray-750">
                    <td className="px-4 py-3">
                      <div>
                        <p className="font-semibold">{record.employee_name || record.employee_id}</p>
                        <p className="text-sm text-gray-400">{record.employee_id}</p>
                      </div>
                    </td>
                    {viewMode === 'range' && (
                      <td className="px-4 py-3 text-gray-400">
                        {formatDate(record.check_in_time)}
                      </td>
                    )}
                    <td className="px-4 py-3">
                      <div className="flex items-center gap-2">
                        <Clock size={16} className="text-green-400" />
                        {formatTime(record.check_in_time)}
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      {record.check_out_time ? (
                        <div className="flex items-center gap-2">
                          <Clock size={16} className="text-blue-400" />
                          {formatTime(record.check_out_time)}
                        </div>
                      ) : (
                        <span className="text-gray-500">-</span>
                      )}
                    </td>
                    <td className="px-4 py-3 text-gray-400">
                      {formatDuration(record.duration_minutes)}
                    </td>
                    <td className="px-4 py-3 text-center">
                      <span
                        className={clsx(
                          'text-sm',
                          record.confidence >= 0.9
                            ? 'text-green-400'
                            : record.confidence >= 0.7
                            ? 'text-yellow-400'
                            : 'text-red-400'
                        )}
                      >
                        {(record.confidence * 100).toFixed(0)}%
                      </span>
                    </td>
                    <td className="px-4 py-3 text-center">
                      <span
                        className={clsx(
                          'text-sm',
                          record.liveness_score >= 0.9
                            ? 'text-green-400'
                            : record.liveness_score >= 0.7
                            ? 'text-yellow-400'
                            : 'text-red-400'
                        )}
                      >
                        {(record.liveness_score * 100).toFixed(0)}%
                      </span>
                    </td>
                    <td className="px-4 py-3 text-center">
                      <span className={clsx('px-2 py-1 rounded text-xs', getStatusBadge(record.status))}>
                        {record.status}
                      </span>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
