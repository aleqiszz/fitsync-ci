import { createClient } from '@supabase/supabase-js'
import { DEV_MOCK_MODE } from './devMockMode'

const rawUrl = import.meta.env.VITE_SUPABASE_URL ?? ''
const supabaseUrl =
  rawUrl.startsWith('/') && typeof window !== 'undefined'
    ? `${window.location.origin}${rawUrl}`
    : rawUrl || (DEV_MOCK_MODE ? 'http://127.0.0.1:54321' : '')

export const supabase = createClient(
  supabaseUrl,
  import.meta.env.VITE_SUPABASE_ANON_KEY || (DEV_MOCK_MODE ? 'local-demo-only-anon-key' : '')
)