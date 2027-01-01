import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

const AI_TARGET = process.env.VITE_PROXY_AI_TARGET || 'http://127.0.0.1:8000'
const DEV_SUPA_TARGET = process.env.VITE_PROXY_SUPABASE_TARGET || 'http://127.0.0.1:54321'
const AI_PATHS = ['/health', '/embed', '/tag', '/shopping-check', '/shopping-optimize']

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: true,
    port: 5174,
    strictPort: true,
    allowedHosts: true,
    proxy: {
      ...Object.fromEntries(AI_PATHS.map(p => [p, { target: AI_TARGET, changeOrigin: true }])),
      '/api/ai': {
        target: AI_TARGET,
        changeOrigin: true,
        rewrite: path => path.replace(/^\/api\/ai/, '') || '/',
      },
      '/_dev_supabase': {
        target: DEV_SUPA_TARGET,
        changeOrigin: true,
        rewrite: (p: string) => p.replace(/^\/_dev_supabase/, ''),
      },
    },
  },
})
