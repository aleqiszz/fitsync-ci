import { useCallback, useEffect, useState } from 'react'
import { listWardrobeItems } from '../../lib/wardrobeRepository'
import type { ClothingItem } from '../../types'

export function useWardrobe() {
  const [items, setItems] = useState<ClothingItem[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [tick, setTick] = useState(0)          // change this number to reload the list

  useEffect(() => {
    let cancelled = false
    listWardrobeItems('owned')
      .then(data => {
        if (cancelled) return
        setItems(data)
        setLoading(false)
      })
      .catch(error => {
        if (cancelled) return
        setError(error instanceof Error ? error.message : 'Could not load wardrobe items.')
        setLoading(false)
      })
    return () => { cancelled = true }
  }, [tick])

  const reload = useCallback(() => {
    setLoading(true)
    setError('')
    setTick(t => t + 1)
  }, [])

  return { items, loading, error, reload }
}
