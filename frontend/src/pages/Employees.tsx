import { useState, useEffect } from 'react'
import { Search, UserPlus, Edit, Trash2, CheckCircle, XCircle, RefreshCw } from 'lucide-react'
import { clsx } from 'clsx'
import { useAttendanceStore } from '../stores/attendanceStore'
import { Link } from 'react-router-dom'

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
  created_at: string
}

export default function Employees() {
  const [employees, setEmployees] = useState<Employee[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [search, setSearch] = useState('')
  const [filterEnrolled, setFilterEnrolled] = useState<'all' | 'enrolled' | 'not_enrolled'>('all')

  const [editingEmployee, setEditingEmployee] = useState<Employee | null>(null)
  const [deleteConfirm, setDeleteConfirm] = useState<string | null>(null)

  const { setEmployees: setStoreEmployees } = useAttendanceStore()

  const fetchEmployees = async () => {
    setLoading(true)
    setError(null)

    try {
      const res = await fetch('/api/employees')
      if (!res.ok) throw new Error('Failed to fetch employees')

      const data = await res.json()
      setEmployees(data)
      setStoreEmployees(data)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load employees')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchEmployees()
  }, [])

  const handleUpdate = async (employee: Employee) => {
    try {
      const res = await fetch(`/api/employees/${employee.employee_id}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: employee.name,
          email: employee.email,
          phone: employee.phone,
          department: employee.department,
          position: employee.position,
          is_active: employee.is_active,
        }),
      })

      if (!res.ok) throw new Error('Failed to update employee')

      setEditingEmployee(null)
      fetchEmployees()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update employee')
    }
  }

  const handleDelete = async (employeeId: string) => {
    try {
      const res = await fetch(`/api/employees/${employeeId}`, {
        method: 'DELETE',
      })

      if (!res.ok) throw new Error('Failed to delete employee')

      setDeleteConfirm(null)
      fetchEmployees()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete employee')
    }
  }

  const filteredEmployees = employees.filter((emp) => {
    const matchesSearch =
      emp.name.toLowerCase().includes(search.toLowerCase()) ||
      emp.employee_id.toLowerCase().includes(search.toLowerCase()) ||
      emp.department?.toLowerCase().includes(search.toLowerCase())

    const matchesFilter =
      filterEnrolled === 'all' ||
      (filterEnrolled === 'enrolled' && emp.is_enrolled) ||
      (filterEnrolled === 'not_enrolled' && !emp.is_enrolled)

    return matchesSearch && matchesFilter
  })

  return (
    <div className="h-full flex flex-col">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h2 className="text-2xl font-bold">Employees</h2>
          <p className="text-gray-400">Manage employee records</p>
        </div>
        <Link
          to="/enrollment"
          className="flex items-center gap-2 px-4 py-2 bg-primary-600 rounded-lg hover:bg-primary-700 transition-colors"
        >
          <UserPlus size={20} />
          Add Employee
        </Link>
      </div>

      {/* Filters */}
      <div className="flex gap-4 mb-4">
        <div className="relative flex-1 max-w-md">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-400" size={20} />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search by name, ID, or department..."
            className="w-full pl-10 pr-4 py-2 bg-gray-800 rounded-lg focus:ring-2 focus:ring-primary-500 outline-none"
          />
        </div>

        <select
          value={filterEnrolled}
          onChange={(e) => setFilterEnrolled(e.target.value as typeof filterEnrolled)}
          className="px-4 py-2 bg-gray-800 rounded-lg focus:ring-2 focus:ring-primary-500 outline-none"
        >
          <option value="all">All Employees</option>
          <option value="enrolled">Enrolled Only</option>
          <option value="not_enrolled">Not Enrolled</option>
        </select>

        <button
          onClick={fetchEmployees}
          className="p-2 bg-gray-800 rounded-lg hover:bg-gray-700 transition-colors"
          title="Refresh"
        >
          <RefreshCw size={20} className={loading ? 'animate-spin' : ''} />
        </button>
      </div>

      {/* Error */}
      {error && (
        <div className="mb-4 p-3 bg-red-900/50 border border-red-500 rounded-lg">
          <p className="text-red-400">{error}</p>
        </div>
      )}

      {/* Table */}
      <div className="flex-1 bg-gray-800 rounded-lg overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full">
            <thead className="bg-gray-700">
              <tr>
                <th className="px-4 py-3 text-left text-sm font-semibold">Employee ID</th>
                <th className="px-4 py-3 text-left text-sm font-semibold">Name</th>
                <th className="px-4 py-3 text-left text-sm font-semibold">Department</th>
                <th className="px-4 py-3 text-left text-sm font-semibold">Position</th>
                <th className="px-4 py-3 text-center text-sm font-semibold">Status</th>
                <th className="px-4 py-3 text-center text-sm font-semibold">Enrolled</th>
                <th className="px-4 py-3 text-right text-sm font-semibold">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-700">
              {loading ? (
                <tr>
                  <td colSpan={7} className="px-4 py-8 text-center text-gray-400">
                    Loading...
                  </td>
                </tr>
              ) : filteredEmployees.length === 0 ? (
                <tr>
                  <td colSpan={7} className="px-4 py-8 text-center text-gray-400">
                    No employees found
                  </td>
                </tr>
              ) : (
                filteredEmployees.map((emp) => (
                  <tr key={emp.id} className="hover:bg-gray-750">
                    <td className="px-4 py-3 font-mono text-sm">{emp.employee_id}</td>
                    <td className="px-4 py-3">
                      {editingEmployee?.id === emp.id ? (
                        <input
                          type="text"
                          value={editingEmployee.name}
                          onChange={(e) =>
                            setEditingEmployee({ ...editingEmployee, name: e.target.value })
                          }
                          className="px-2 py-1 bg-gray-700 rounded"
                        />
                      ) : (
                        emp.name
                      )}
                    </td>
                    <td className="px-4 py-3 text-gray-400">
                      {editingEmployee?.id === emp.id ? (
                        <input
                          type="text"
                          value={editingEmployee.department || ''}
                          onChange={(e) =>
                            setEditingEmployee({ ...editingEmployee, department: e.target.value })
                          }
                          className="px-2 py-1 bg-gray-700 rounded"
                        />
                      ) : (
                        emp.department || '-'
                      )}
                    </td>
                    <td className="px-4 py-3 text-gray-400">
                      {editingEmployee?.id === emp.id ? (
                        <input
                          type="text"
                          value={editingEmployee.position || ''}
                          onChange={(e) =>
                            setEditingEmployee({ ...editingEmployee, position: e.target.value })
                          }
                          className="px-2 py-1 bg-gray-700 rounded"
                        />
                      ) : (
                        emp.position || '-'
                      )}
                    </td>
                    <td className="px-4 py-3 text-center">
                      <span
                        className={clsx(
                          'inline-flex items-center gap-1 px-2 py-1 rounded text-xs',
                          emp.is_active
                            ? 'bg-green-900/50 text-green-400'
                            : 'bg-red-900/50 text-red-400'
                        )}
                      >
                        {emp.is_active ? (
                          <>
                            <CheckCircle size={12} /> Active
                          </>
                        ) : (
                          <>
                            <XCircle size={12} /> Inactive
                          </>
                        )}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-center">
                      {emp.is_enrolled ? (
                        <span className="inline-flex items-center gap-1 px-2 py-1 rounded text-xs bg-blue-900/50 text-blue-400">
                          <CheckCircle size={12} /> Yes
                        </span>
                      ) : (
                        <Link
                          to="/enrollment"
                          className="inline-flex items-center gap-1 px-2 py-1 rounded text-xs bg-yellow-900/50 text-yellow-400 hover:bg-yellow-900/70"
                        >
                          Enroll
                        </Link>
                      )}
                    </td>
                    <td className="px-4 py-3 text-right">
                      {editingEmployee?.id === emp.id ? (
                        <div className="flex items-center justify-end gap-2">
                          <button
                            onClick={() => handleUpdate(editingEmployee)}
                            className="p-1 text-green-400 hover:bg-gray-700 rounded"
                          >
                            <CheckCircle size={18} />
                          </button>
                          <button
                            onClick={() => setEditingEmployee(null)}
                            className="p-1 text-gray-400 hover:bg-gray-700 rounded"
                          >
                            <XCircle size={18} />
                          </button>
                        </div>
                      ) : deleteConfirm === emp.employee_id ? (
                        <div className="flex items-center justify-end gap-2">
                          <span className="text-xs text-red-400">Delete?</span>
                          <button
                            onClick={() => handleDelete(emp.employee_id)}
                            className="p-1 text-red-400 hover:bg-gray-700 rounded"
                          >
                            <CheckCircle size={18} />
                          </button>
                          <button
                            onClick={() => setDeleteConfirm(null)}
                            className="p-1 text-gray-400 hover:bg-gray-700 rounded"
                          >
                            <XCircle size={18} />
                          </button>
                        </div>
                      ) : (
                        <div className="flex items-center justify-end gap-2">
                          <button
                            onClick={() => setEditingEmployee(emp)}
                            className="p-1 text-gray-400 hover:bg-gray-700 rounded hover:text-white"
                          >
                            <Edit size={18} />
                          </button>
                          <button
                            onClick={() => setDeleteConfirm(emp.employee_id)}
                            className="p-1 text-gray-400 hover:bg-gray-700 rounded hover:text-red-400"
                          >
                            <Trash2 size={18} />
                          </button>
                        </div>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Summary */}
      <div className="mt-4 flex gap-4 text-sm text-gray-400">
        <span>Total: {employees.length}</span>
        <span>Enrolled: {employees.filter((e) => e.is_enrolled).length}</span>
        <span>Active: {employees.filter((e) => e.is_active).length}</span>
      </div>
    </div>
  )
}
