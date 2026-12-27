import { useState } from 'react'
import { NavLink } from 'react-router-dom'
import { supabase } from '../lib/supabase'
import Button from './Button'
import BrandLogo from './BrandLogo'
import { DEV_MOCK_MODE } from '../lib/devMockMode'
import { resetLocalDemoData } from '../lib/wardrobeRepository'

const LINKS = [
  { to: '/', label: 'Wardrobe' },
  { to: '/insights', label: 'Insights' },
]

export default function Navbar() {
  const [open, setOpen] = useState(false)
  const link = ({ isActive }: { isActive: boolean }) =>
    `rounded-lg px-3 py-2 text-sm font-medium ${isActive ? 'bg-brand text-white' : 'text-ink hover:bg-ink/5'}`

  return (
    <header className='sticky top-0 z-20 border-b border-ink/10 bg-surface'>
      <div className='relative mx-auto flex max-w-6xl items-center justify-between p-3'>
        <BrandLogo className='h-9 w-9 rounded-lg' />
        <button className='rounded-lg border border-ink/20 px-3 py-1 text-sm md:hidden'
          onClick={() => setOpen(!open)} aria-expanded={open} aria-controls='main-nav'>
          {open ? 'Close' : 'Menu'}
        </button>
        <nav id='main-nav' aria-label='Main' className={`${open ? 'flex' : 'hidden'} absolute left-0 top-full w-full flex-col gap-1 border-b border-ink/10 bg-surface p-3 md:static md:flex md:w-auto md:flex-row md:items-center md:border-0 md:p-0`}>
          {LINKS.map(l => (
            <NavLink key={l.to} to={l.to} end={l.to === '/'} className={link} onClick={() => setOpen(false)}>
              {l.label}
            </NavLink>
          ))}
          {DEV_MOCK_MODE ? (
            <Button variant='secondary' onClick={() => {
              if (!window.confirm('Reset local demo data to the sample wardrobe?')) return
              try {
                resetLocalDemoData()
                window.location.reload()
              } catch (error) {
                window.alert(error instanceof Error ? error.message : 'Could not reset local demo data.')
              }
            }}>Reset demo data</Button>
          ) : (
            <Button variant='secondary' onClick={() => supabase.auth.signOut()}>Log out</Button>
          )}
        </nav>
      </div>
    </header>
  )
}
