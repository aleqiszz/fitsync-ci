import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'
import type { Session, User } from '@supabase/supabase-js'
import { supabase } from './supabase'
import { DEV_MOCK_MODE, DEV_MOCK_USER_ID } from './devMockMode'

interface AuthState { user: Pick<User, 'id'> | null; loading: boolean }
const AuthContext = createContext<AuthState>({ user: null, loading: true })
const demoUser: Pick<User, 'id'> = { id: DEV_MOCK_USER_ID }

export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session | null>(null)
  const [loading, setLoading] = useState(!DEV_MOCK_MODE)

  useEffect(() => {
    if (DEV_MOCK_MODE) return
    supabase.auth.getSession().then(({ data }) => {
      setSession(data.session)
      setLoading(false)
    })
    // runs again whenever the user logs in or out
    const { data: sub } = supabase.auth.onAuthStateChange((event, s) => {
      setSession(s)
      // Someone opened a "reset your password" email link. Whatever page it landed on, show the new-password form.
      if (event === 'PASSWORD_RECOVERY' && window.location.pathname !== '/reset-password') {
        window.location.replace('/reset-password')
      }
    })
    return () => sub.subscription.unsubscribe()
  }, [])

  const user = DEV_MOCK_MODE ? demoUser : session?.user ?? null
  return <AuthContext.Provider value={{ user, loading }}>{children}</AuthContext.Provider>
}

// eslint-disable-next-line react-refresh/only-export-components
export const useAuth = () => useContext(AuthContext)