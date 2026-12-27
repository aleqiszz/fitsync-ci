import { test } from 'node:test'
import assert from 'node:assert/strict'
import { shouldEnableDevMockMode } from '../../src/lib/devMockMode.ts'

test('local mock mode requires dev mode and an explicit true flag', () => {
  assert.equal(shouldEnableDevMockMode({ DEV: true, VITE_DEV_AUTH_BYPASS: 'true' }), true)
  assert.equal(shouldEnableDevMockMode({ DEV: false, VITE_DEV_AUTH_BYPASS: 'true' }), false)
  assert.equal(shouldEnableDevMockMode({ DEV: true, VITE_DEV_AUTH_BYPASS: 'false' }), false)
  assert.equal(shouldEnableDevMockMode(undefined), false)
})
