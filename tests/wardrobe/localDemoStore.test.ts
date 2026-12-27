import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createDemoStore, LOCAL_DEMO_STORAGE_KEY, type DemoStorage } from '../../src/lib/devMockStore.ts'

function memoryStorage(): DemoStorage {
  const values = new Map<string, string>()
  return {
    getItem: key => values.get(key) ?? null,
    setItem: (key, value) => { values.set(key, value) },
    removeItem: key => { values.delete(key) },
  }
}

test('first local demo load seeds owned wardrobe, candidate, and wear history', () => {
  const storage = memoryStorage()
  const store = createDemoStore(storage)

  assert.equal(store.listItems('owned').length, 8)
  assert.equal(store.listItems('considering').length, 1)
  assert.ok(store.listWears().length >= 5)
  assert.ok(storage.getItem(LOCAL_DEMO_STORAGE_KEY))
})

test('local item and wear changes persist and reset restores sample data', () => {
  const storage = memoryStorage()
  const store = createDemoStore(storage)
  const added = store.createItem({
    name: 'Local test jacket', category: 'outerwear', color: '#808080', pattern: 'plain',
    season: 'cool', formality: 3, image_url: 'data:image/jpeg;base64,dGVzdA==',
  })
  assert.equal(added.user_id, 'local-demo')
  assert.equal(added.image_url, 'data:image/jpeg;base64,dGVzdA==')
  assert.ok(store.listItems('owned').some(item => item.id === added.id))

  const before = store.listItems('owned').find(item => item.id === 'demo-dress-green')
  assert.ok(before)

  store.addWear(before.id, '2026-12-24')
  store.syncWearSummary(before.id)
  assert.equal(store.listItems('owned').find(item => item.id === before.id)?.wear_count, 1)
  assert.equal(store.listWearHistory(before.id)[0]?.worn_on, '2026-12-24')

  store.updateItem(before.id, { name: 'Updated demo dress' })
  assert.equal(store.listItems('owned').find(item => item.id === before.id)?.name, 'Updated demo dress')
  store.deleteItem(before.id)
  assert.equal(store.listItems('owned').some(item => item.id === before.id), false)
  assert.equal(store.listWearHistory(before.id).length, 0)

  store.reset()
  assert.equal(store.listItems('owned').length, 8)
})

test('local wear history rejects duplicate dates and malformed saved data', () => {
  const storage = memoryStorage()
  const store = createDemoStore(storage)
  assert.throws(() => store.addWear('demo-top-navy', store.listWearHistory('demo-top-navy')[0].worn_on), /already logged/)

  storage.setItem(LOCAL_DEMO_STORAGE_KEY, '{bad json')
  assert.throws(() => store.listItems(), /unreadable/)
})
