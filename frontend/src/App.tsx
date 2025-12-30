import { BrowserRouter, Routes, Route, Link, useLocation } from 'react-router-dom'
import { Camera, UserPlus, Users, ClipboardList, BarChart3 } from 'lucide-react'
import { clsx } from 'clsx'

import Recognition from './pages/Recognition'
import Enrollment from './pages/Enrollment'
import Employees from './pages/Employees'
import Attendance from './pages/Attendance'
import Dashboard from './pages/Dashboard'

function NavLink({ to, icon: Icon, children }: { to: string; icon: React.ElementType; children: React.ReactNode }) {
  const location = useLocation()
  const isActive = location.pathname === to

  return (
    <Link
      to={to}
      className={clsx(
        'flex items-center gap-2 px-4 py-2 rounded-lg transition-colors',
        isActive
          ? 'bg-primary-600 text-white'
          : 'text-gray-400 hover:bg-gray-800 hover:text-white'
      )}
    >
      <Icon size={20} />
      <span>{children}</span>
    </Link>
  )
}

function Layout({ children }: { children: React.ReactNode }) {
  return (
    <div className="min-h-screen flex">
      {/* Sidebar */}
      <aside className="w-64 bg-gray-800 p-4 flex flex-col">
        <div className="mb-8">
          <h1 className="text-xl font-bold text-white">AI Attendance</h1>
          <p className="text-sm text-gray-400">Face Recognition System</p>
        </div>

        <nav className="flex flex-col gap-2">
          <NavLink to="/" icon={Camera}>Recognition</NavLink>
          <NavLink to="/enrollment" icon={UserPlus}>Enrollment</NavLink>
          <NavLink to="/employees" icon={Users}>Employees</NavLink>
          <NavLink to="/attendance" icon={ClipboardList}>Attendance</NavLink>
          <NavLink to="/dashboard" icon={BarChart3}>Dashboard</NavLink>
        </nav>

        <div className="mt-auto pt-4 border-t border-gray-700">
          <div className="text-xs text-gray-500">
            <p>Face Detection: RetinaFace</p>
            <p>Recognition: ArcFace</p>
            <p>Backend: TensorRT</p>
          </div>
        </div>
      </aside>

      {/* Main content */}
      <main className="flex-1 p-6 overflow-auto">
        {children}
      </main>
    </div>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <Layout>
        <Routes>
          <Route path="/" element={<Recognition />} />
          <Route path="/enrollment" element={<Enrollment />} />
          <Route path="/employees" element={<Employees />} />
          <Route path="/attendance" element={<Attendance />} />
          <Route path="/dashboard" element={<Dashboard />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  )
}
