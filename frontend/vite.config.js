import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const target = process.env.RESEARCHHUB_API_TARGET || 'http://127.0.0.1:8000'
const proxy = Object.fromEntries(['/api', '/health', '/ready'].map(path => [path, { target }]))

export default defineConfig({
  plugins: [react()],
  server: { host: '127.0.0.1', port: 5173, strictPort: true, proxy },
  preview: { host: '127.0.0.1', port: 4173, strictPort: true, proxy },
})
