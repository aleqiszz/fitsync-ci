interface DevEnvironment {
  DEV?: boolean
  VITE_DEV_AUTH_BYPASS?: string
}

export function shouldEnableDevMockMode(env: DevEnvironment | undefined): boolean {
  return env?.DEV === true && env.VITE_DEV_AUTH_BYPASS === 'true'
}

const viteEnv = (import.meta as ImportMeta & { env?: DevEnvironment }).env

export const DEV_MOCK_MODE = shouldEnableDevMockMode(viteEnv)
export const DEV_MOCK_USER_ID = 'local-demo'
