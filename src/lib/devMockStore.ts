import type { Category, ClothingItem } from '../types'
import type { WearRow } from './insightsApi'

export type DemoStatus = 'owned' | 'considering'

export interface DemoItem extends ClothingItem {
  status: DemoStatus
  created_at: string
  price?: number | null
  brand?: string | null
}

export interface DemoItemInput {
  name: string
  category: string
  color: string
  pattern: string
  season: string
  formality: number
  formality_levels?: number[] | null
  subtype?: string | null
  fabric?: string | null
  tags?: string[]
  wear_count?: number
  last_worn_at?: string | null
  image_url?: string | null
  embedding?: number[] | null
  color_feat?: number[] | null
  created_at?: string
  status?: DemoStatus
  price?: number | null
  brand?: string | null
  user_id?: string
}

export interface DemoWear extends WearRow {
  id: string
}

interface DemoState {
  version: 1
  items: DemoItem[]
  wears: DemoWear[]
}

export interface DemoStorage {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
  removeItem(key: string): void
}

const STORAGE_KEY = 'fitsync.local-demo.v1'
const CATEGORY_VALUES: Category[] = ['top', 'bottom', 'outerwear', 'dress', 'shoes', 'accessory']

const daysAgo = (count: number) => {
  const date = new Date()
  date.setDate(date.getDate() - count)
  return date.toISOString().slice(0, 10)
}

function isCategory(value: string): value is Category {
  return CATEGORY_VALUES.includes(value as Category)
}

function createItem(input: DemoItemInput, id: string): DemoItem {
  if (!isCategory(input.category)) throw new Error(`Unsupported wardrobe category: ${input.category}`)
  return {
    id,
    user_id: input.user_id ?? 'local-demo',
    name: input.name,
    image_url: input.image_url ?? null,
    category: input.category,
    color: input.color,
    pattern: input.pattern,
    fabric: input.fabric ?? null,
    season: input.season,
    formality: input.formality,
    formality_levels: input.formality_levels ?? [input.formality],
    tags: input.tags ?? [],
    wear_count: input.wear_count ?? 0,
    last_worn_at: input.last_worn_at ?? null,
    subtype: input.subtype ?? null,
    embedding: input.embedding ?? null,
    color_feat: input.color_feat ?? null,
    status: input.status ?? 'owned',
    created_at: input.created_at ?? new Date().toISOString(),
    price: input.price ?? null,
    brand: input.brand ?? null,
  }
}

function createSeed(): DemoState {
  const items = [
    createItem({
      name: 'Navy everyday shirt', category: 'top', color: '#254676', pattern: 'plain', fabric: 'cotton',
      season: 'all', formality: 3, formality_levels: [2, 3, 4], wear_count: 12, last_worn_at: daysAgo(2),
      created_at: daysAgo(220),
    }, 'demo-top-navy'),
    createItem({
      name: 'White cotton tee', category: 'top', color: '#f5f5f0', pattern: 'plain', fabric: 'cotton',
      season: 'hot', formality: 2, formality_levels: [1, 2, 3], wear_count: 18, last_worn_at: daysAgo(1),
      created_at: daysAgo(180),
    }, 'demo-top-white'),
    createItem({
      name: 'Floral weekend blouse', category: 'top', color: '#ce7658', pattern: 'floral', fabric: 'linen',
      season: 'hot', formality: 3, formality_levels: [2, 3], wear_count: 3, last_worn_at: daysAgo(71),
      created_at: daysAgo(150),
    }, 'demo-top-floral'),
    createItem({
      name: 'Black straight-leg trousers', category: 'bottom', color: '#1a1a1a', pattern: 'plain', fabric: 'cotton',
      season: 'all', formality: 3, formality_levels: [2, 3, 4], wear_count: 9, last_worn_at: daysAgo(4),
      created_at: daysAgo(200),
    }, 'demo-bottom-black'),
    createItem({
      name: 'Blue denim jeans', category: 'bottom', color: '#4a6fa5', pattern: 'plain', fabric: 'denim',
      season: 'all', formality: 2, formality_levels: [1, 2, 3], wear_count: 7, last_worn_at: daysAgo(10),
      created_at: daysAgo(170),
    }, 'demo-bottom-denim'),
    createItem({
      name: 'White sneakers', category: 'shoes', color: '#f5f5f5', pattern: 'plain', fabric: 'canvas',
      season: 'all', formality: 2, formality_levels: [1, 2, 3], wear_count: 14, last_worn_at: daysAgo(3),
      created_at: daysAgo(160),
    }, 'demo-shoes-white'),
    createItem({
      name: 'Beige light jacket', category: 'outerwear', color: '#d8c3a5', pattern: 'plain', fabric: 'linen',
      season: 'cool', formality: 3, formality_levels: [2, 3, 4], wear_count: 2, last_worn_at: daysAgo(58),
      created_at: daysAgo(130),
    }, 'demo-outer-beige'),
    createItem({
      name: 'Green day dress', category: 'dress', color: '#4a7c59', pattern: 'plain', fabric: 'cotton',
      season: 'hot', formality: 3, formality_levels: [2, 3], wear_count: 0, last_worn_at: null,
      created_at: daysAgo(90),
    }, 'demo-dress-green'),
    createItem({
      name: 'Olive linen trousers (considering)', category: 'bottom', color: '#6b7a3a', pattern: 'plain',
      fabric: 'linen', season: 'hot', formality: 2, formality_levels: [2, 3], status: 'considering',
      price: 68, brand: 'FitSync demo', created_at: daysAgo(1),
    }, 'demo-candidate-olive'),
  ]

  const wears: DemoWear[] = [
    { id: 'demo-wear-navy-1', item_id: 'demo-top-navy', worn_on: daysAgo(2) },
    { id: 'demo-wear-navy-2', item_id: 'demo-top-navy', worn_on: daysAgo(8) },
    { id: 'demo-wear-navy-3', item_id: 'demo-top-navy', worn_on: daysAgo(16) },
    { id: 'demo-wear-white-1', item_id: 'demo-top-white', worn_on: daysAgo(1) },
    { id: 'demo-wear-white-2', item_id: 'demo-top-white', worn_on: daysAgo(5) },
    { id: 'demo-wear-black-1', item_id: 'demo-bottom-black', worn_on: daysAgo(4) },
    { id: 'demo-wear-denim-1', item_id: 'demo-bottom-denim', worn_on: daysAgo(10) },
    { id: 'demo-wear-shoes-1', item_id: 'demo-shoes-white', worn_on: daysAgo(3) },
    { id: 'demo-wear-jacket-1', item_id: 'demo-outer-beige', worn_on: daysAgo(58) },
  ]

  return { version: 1, items, wears }
}

function isDemoState(value: unknown): value is DemoState {
  if (typeof value !== 'object' || value === null) return false
  const state = value as Record<string, unknown>
  return state.version === 1 && Array.isArray(state.items) && Array.isArray(state.wears)
}

export function createDemoStore(storage: DemoStorage) {
  function write(state: DemoState) {
    try {
      storage.setItem(STORAGE_KEY, JSON.stringify(state))
    } catch {
      throw new Error('Could not save local demo data. Browser storage may be full or disabled.')
    }
  }

  function read(): DemoState {
    const raw = storage.getItem(STORAGE_KEY)
    if (raw === null) {
      const state = createSeed()
      write(state)
      return state
    }
    let parsed: unknown
    try {
      parsed = JSON.parse(raw)
    } catch {
      throw new Error('Local demo data is unreadable. Reset the demo data to continue.')
    }
    if (!isDemoState(parsed)) throw new Error('Local demo data has an unsupported format. Reset the demo data to continue.')
    return parsed
  }

  return {
    listItems(status?: DemoStatus): DemoItem[] {
      return read().items
        .filter(item => !status || item.status === status)
        .sort((a, b) => b.created_at.localeCompare(a.created_at))
    },

    listWears(since?: string): DemoWear[] {
      return read().wears
        .filter(wear => !since || wear.worn_on >= since)
        .sort((a, b) => b.worn_on.localeCompare(a.worn_on))
    },

    listWearHistory(itemId: string): DemoWear[] {
      return read().wears
        .filter(wear => wear.item_id === itemId)
        .sort((a, b) => b.worn_on.localeCompare(a.worn_on))
    },

    createItem(input: DemoItemInput): DemoItem {
      const state = read()
      const item = createItem(input, crypto.randomUUID())
      state.items.push(item)
      write(state)
      return item
    },

    updateItem(id: string, patch: Partial<DemoItemInput>) {
      const state = read()
      const index = state.items.findIndex(item => item.id === id)
      if (index < 0) throw new Error('Wardrobe item was not found in local demo data.')
      const current = state.items[index]
      const merged = { ...current, ...patch, id, user_id: current.user_id }
      if (!isCategory(merged.category)) throw new Error(`Unsupported wardrobe category: ${merged.category}`)
      state.items[index] = {
        ...merged,
        category: merged.category,
        formality_levels: merged.formality_levels ?? [merged.formality],
        tags: merged.tags ?? [],
        status: merged.status ?? current.status,
        created_at: merged.created_at ?? current.created_at,
        price: merged.price ?? null,
        brand: merged.brand ?? null,
      }
      write(state)
    },

    deleteItem(id: string) {
      const state = read()
      state.items = state.items.filter(item => item.id !== id)
      state.wears = state.wears.filter(wear => wear.item_id !== id)
      write(state)
    },

    addWear(itemId: string, wornOn: string) {
      const state = read()
      if (!state.items.some(item => item.id === itemId)) throw new Error('Wardrobe item was not found in local demo data.')
      if (state.wears.some(wear => wear.item_id === itemId && wear.worn_on === wornOn)) {
        throw new Error('You already logged this day.')
      }
      state.wears.push({ id: crypto.randomUUID(), item_id: itemId, worn_on: wornOn })
      write(state)
    },

    updateWear(id: string, wornOn: string) {
      const state = read()
      const wear = state.wears.find(entry => entry.id === id)
      if (!wear) throw new Error('Wear history entry was not found in local demo data.')
      if (state.wears.some(entry => entry.id !== id && entry.item_id === wear.item_id && entry.worn_on === wornOn)) {
        throw new Error('You already logged this day.')
      }
      wear.worn_on = wornOn
      write(state)
    },

    deleteWear(id: string) {
      const state = read()
      const filtered = state.wears.filter(wear => wear.id !== id)
      if (filtered.length === state.wears.length) throw new Error('Wear history entry was not found in local demo data.')
      state.wears = filtered
      write(state)
    },

    syncWearSummary(itemId: string) {
      const state = read()
      const item = state.items.find(entry => entry.id === itemId)
      if (!item) throw new Error('Wardrobe item was not found in local demo data.')
      const entries = state.wears.filter(wear => wear.item_id === itemId).sort((a, b) => b.worn_on.localeCompare(a.worn_on))
      item.wear_count = entries.length
      item.last_worn_at = entries[0]?.worn_on ?? null
      write(state)
    },

    reset() {
      storage.removeItem(STORAGE_KEY)
    },
  }
}

export const LOCAL_DEMO_STORAGE_KEY = STORAGE_KEY
