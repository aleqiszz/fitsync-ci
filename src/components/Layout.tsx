import { Outlet } from 'react-router-dom'
import Navbar from './Navbar'
import { DEV_MOCK_MODE } from '../lib/devMockMode'

export default function Layout() {
  return (
    <>
      <Navbar />
      {DEV_MOCK_MODE && (
        <aside role='status' className='mx-auto mt-3 max-w-6xl rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm text-amber-950'>
          Local demo data: sample items, edits, and photos are stored in this browser, not Supabase. Tagging, embeddings,
          Insights, and shopping checks are real requests to the configured AI service and require it to be available.
        </aside>
      )}
      <main className='mx-auto max-w-6xl p-4'>
        <Outlet />
      </main>
    </>
  )
}
