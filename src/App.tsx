import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import { AuthProvider } from './lib/auth'
import Protected from './components/Protected'
import Layout from './components/Layout'
import Login from './pages/Login'
import ResetPassword from './pages/ResetPassword'
import Wardrobe from './pages/Wardrobe'
import Insights from './pages/Insights'
import { DEV_MOCK_MODE } from './lib/devMockMode'

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Routes>
          {DEV_MOCK_MODE ? (
            <Route element={<Protected><Layout /></Protected>}>
              <Route path='/' element={<Wardrobe />} />
              <Route path='/insights' element={<Insights />} />
              <Route path='*' element={<Navigate to='/' replace />} />
            </Route>
          ) : (
            <>
              <Route path='/login' element={<Login />} />
              <Route path='/reset-password' element={<ResetPassword />} />
              <Route element={<Protected><Layout /></Protected>}>
                <Route path='/' element={<Wardrobe />} />
                <Route path='/insights' element={<Insights />} />
                <Route path='*' element={<Navigate to='/' replace />} />
              </Route>
            </>
          )}
        </Routes>
      </BrowserRouter>
    </AuthProvider>
  )
}
