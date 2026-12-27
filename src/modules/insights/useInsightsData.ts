import { useCallback, useEffect, useState } from 'react'
import { listWardrobeItems, listWearRows } from '../../lib/wardrobeRepository'
import type { WearRow, InsightItemRow } from '../../lib/insightsApi'

// Pieces you are thinking of buying (status = 'considering').
export function useCandidates() {
  const [candidates, setCandidates] = useState<InsightItemRow[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [tick, setTick] = useState(0)

  useEffect(() => {
    let cancelled = false
    listWardrobeItems('considering')
      .then(data => {
        if (cancelled) return
        setCandidates(data)
        setLoading(false)
      })
      .catch(error => {
        if (cancelled) return
        setError(error instanceof Error ? error.message : 'Could not load saved shopping items.')
        setLoading(false)
      })
    return () => { cancelled = true }
  }, [tick])

  const reload = useCallback(() => {
    setLoading(true)
    setError('')
    setTick(t => t + 1)
  }, [])
  return { candidates, loading, error, reload }
}

// The dated wear log for the last 400 days.
export function useWearRows() {
  const [wears, setWears] = useState<WearRow[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false
    const since = new Date(Date.now() - 400 * 86400000).toISOString().slice(0, 10)
    listWearRows(since)
      .then(data => {
        if (cancelled) return
        setWears(data)
        setLoading(false)
      })
      .catch(error => {
        if (cancelled) return
        setError(error instanceof Error ? error.message : 'Could not load wear history.')
        setLoading(false)
      })
    return () => { cancelled = true }
  }, [])

  return { wears, loading, error }
}
