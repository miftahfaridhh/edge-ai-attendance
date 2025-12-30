import { useState, useEffect } from 'react'
import { Users, UserCheck, Clock, Activity, TrendingUp, TrendingDown } from 'lucide-react'
import { clsx } from 'clsx'

interface DashboardStats {
  total_employees: number
  enrolled_employees: number
  checked_in_today: number
  total_attendance_today: number
  avg_check_in_time?: string
  avg_confidence: number
  recognition_rate: number
}

interface RecentActivity {
  id: string
  employee_id: string
  employee_name?: string
  action: 'check_in' | 'check_out'
  timestamp: string
  confidence: number
}

interface HourlyData {
  hour: number
  count: number
}

export default function Dashboard() {
  const [stats, setStats] = useState<DashboardStats | null>(null)
  const [recentActivity, setRecentActivity] = useState<RecentActivity[]>([])
  const [hourlyData, setHourlyData] = useState<HourlyData[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const fetchDashboardData = async () => {
    setLoading(true)
    setError(null)

    try {
      // Fetch stats
      const statsRes = await fetch('/api/metrics/stats')
      if (statsRes.ok) {
        const statsData = await statsRes.json()
        setStats(statsData)
      }

      // Fetch recent activity
      const activityRes = await fetch('/api/attendance/recent?limit=10')
      if (activityRes.ok) {
        const activityData = await activityRes.json()
        setRecentActivity(activityData)
      }

      // Generate hourly data (mock for now, would come from API)
      const hours = Array.from({ length: 24 }, (_, i) => ({
        hour: i,
        count: Math.floor(Math.random() * 20),
      }))
      setHourlyData(hours)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load dashboard')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchDashboardData()
    const interval = setInterval(fetchDashboardData, 30000) // Refresh every 30s
    return () => clearInterval(interval)
  }, [])

  const formatTime = (dateString: string) => {
    return new Date(dateString).toLocaleTimeString('en-US', {
      hour: '2-digit',
      minute: '2-digit',
    })
  }

  const formatRelativeTime = (dateString: string) => {
    const diff = Date.now() - new Date(dateString).getTime()
    const minutes = Math.floor(diff / 60000)
    if (minutes < 1) return 'Just now'
    if (minutes < 60) return `${minutes}m ago`
    const hours = Math.floor(minutes / 60)
    if (hours < 24) return `${hours}h ago`
    return `${Math.floor(hours / 24)}d ago`
  }

  const maxHourlyCount = Math.max(...hourlyData.map((h) => h.count), 1)

  if (loading && !stats) {
    return (
      <div className="h-full flex items-center justify-center">
        <div className="text-gray-400">Loading dashboard...</div>
      </div>
    )
  }

  return (
    <div className="h-full flex flex-col gap-6">
      <div>
        <h2 className="text-2xl font-bold">Dashboard</h2>
        <p className="text-gray-400">Real-time attendance overview</p>
      </div>

      {error && (
        <div className="p-3 bg-red-900/50 border border-red-500 rounded-lg">
          <p className="text-red-400">{error}</p>
        </div>
      )}

      {/* Stats Grid */}
      <div className="grid grid-cols-4 gap-4">
        <StatCard
          icon={Users}
          label="Total Employees"
          value={stats?.total_employees || 0}
          color="blue"
        />
        <StatCard
          icon={UserCheck}
          label="Enrolled"
          value={stats?.enrolled_employees || 0}
          subValue={stats ? `${((stats.enrolled_employees / stats.total_employees) * 100).toFixed(0)}%` : undefined}
          color="green"
        />
        <StatCard
          icon={Clock}
          label="Checked In Today"
          value={stats?.checked_in_today || 0}
          subValue={stats ? `of ${stats.total_employees}` : undefined}
          color="purple"
        />
        <StatCard
          icon={Activity}
          label="Recognition Rate"
          value={`${((stats?.recognition_rate || 0) * 100).toFixed(1)}%`}
          trend={stats?.recognition_rate && stats.recognition_rate > 0.9 ? 'up' : 'down'}
          color="orange"
        />
      </div>

      {/* Main Content */}
      <div className="flex-1 grid grid-cols-3 gap-4">
        {/* Hourly Activity Chart */}
        <div className="col-span-2 bg-gray-800 rounded-lg p-4">
          <h3 className="text-lg font-semibold mb-4">Today's Activity</h3>
          <div className="h-48 flex items-end gap-1">
            {hourlyData.map((data) => (
              <div key={data.hour} className="flex-1 flex flex-col items-center gap-1">
                <div
                  className="w-full bg-primary-600 rounded-t transition-all"
                  style={{ height: `${(data.count / maxHourlyCount) * 100}%`, minHeight: '4px' }}
                />
                <span className="text-xs text-gray-500">
                  {data.hour.toString().padStart(2, '0')}
                </span>
              </div>
            ))}
          </div>
          <p className="text-xs text-gray-500 mt-2 text-center">Hour of Day (24h)</p>
        </div>

        {/* Recent Activity */}
        <div className="bg-gray-800 rounded-lg p-4 flex flex-col">
          <h3 className="text-lg font-semibold mb-4">Recent Activity</h3>
          <div className="flex-1 overflow-auto space-y-2">
            {recentActivity.length === 0 ? (
              <p className="text-gray-400 text-center py-4">No recent activity</p>
            ) : (
              recentActivity.map((activity) => (
                <div
                  key={activity.id}
                  className="flex items-center gap-3 p-2 rounded-lg bg-gray-700/50"
                >
                  <div
                    className={clsx(
                      'w-2 h-2 rounded-full',
                      activity.action === 'check_in' ? 'bg-green-500' : 'bg-blue-500'
                    )}
                  />
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium truncate">
                      {activity.employee_name || activity.employee_id}
                    </p>
                    <p className="text-xs text-gray-400">
                      {activity.action === 'check_in' ? 'Checked in' : 'Checked out'}
                    </p>
                  </div>
                  <div className="text-right">
                    <p className="text-xs text-gray-400">{formatRelativeTime(activity.timestamp)}</p>
                    <p className="text-xs text-gray-500">{formatTime(activity.timestamp)}</p>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      {/* Performance Metrics */}
      <div className="grid grid-cols-3 gap-4">
        <MetricCard
          label="Avg Confidence"
          value={((stats?.avg_confidence || 0) * 100).toFixed(1)}
          unit="%"
          threshold={90}
          current={(stats?.avg_confidence || 0) * 100}
        />
        <MetricCard
          label="Today's Check-ins"
          value={stats?.total_attendance_today || 0}
          unit=""
          threshold={stats?.total_employees || 100}
          current={stats?.total_attendance_today || 0}
        />
        <MetricCard
          label="Avg Check-in Time"
          value={stats?.avg_check_in_time || '09:00'}
          unit=""
          info="Target: 09:00"
        />
      </div>
    </div>
  )
}

interface StatCardProps {
  icon: React.ElementType
  label: string
  value: number | string
  subValue?: string
  trend?: 'up' | 'down'
  color: 'blue' | 'green' | 'purple' | 'orange'
}

function StatCard({ icon: Icon, label, value, subValue, trend, color }: StatCardProps) {
  const colorStyles = {
    blue: 'bg-blue-600/20 text-blue-400',
    green: 'bg-green-600/20 text-green-400',
    purple: 'bg-purple-600/20 text-purple-400',
    orange: 'bg-orange-600/20 text-orange-400',
  }

  return (
    <div className="bg-gray-800 rounded-lg p-4">
      <div className="flex items-center justify-between mb-2">
        <div className={clsx('p-2 rounded-lg', colorStyles[color])}>
          <Icon size={20} />
        </div>
        {trend && (
          <div
            className={clsx(
              'flex items-center gap-1 text-xs',
              trend === 'up' ? 'text-green-400' : 'text-red-400'
            )}
          >
            {trend === 'up' ? <TrendingUp size={14} /> : <TrendingDown size={14} />}
          </div>
        )}
      </div>
      <p className="text-2xl font-bold">{value}</p>
      <div className="flex items-center justify-between">
        <p className="text-sm text-gray-400">{label}</p>
        {subValue && <p className="text-xs text-gray-500">{subValue}</p>}
      </div>
    </div>
  )
}

interface MetricCardProps {
  label: string
  value: number | string
  unit: string
  threshold?: number
  current?: number
  info?: string
}

function MetricCard({ label, value, unit, threshold, current, info }: MetricCardProps) {
  const percentage = threshold && current ? (current / threshold) * 100 : 0

  return (
    <div className="bg-gray-800 rounded-lg p-4">
      <p className="text-sm text-gray-400 mb-1">{label}</p>
      <p className="text-xl font-bold mb-2">
        {value}
        {unit && <span className="text-sm text-gray-400 ml-1">{unit}</span>}
      </p>
      {threshold && (
        <div className="h-2 bg-gray-700 rounded-full overflow-hidden">
          <div
            className={clsx(
              'h-full rounded-full transition-all',
              percentage >= 80 ? 'bg-green-500' : percentage >= 50 ? 'bg-yellow-500' : 'bg-red-500'
            )}
            style={{ width: `${Math.min(percentage, 100)}%` }}
          />
        </div>
      )}
      {info && <p className="text-xs text-gray-500 mt-1">{info}</p>}
    </div>
  )
}
