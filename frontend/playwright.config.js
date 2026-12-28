import { defineConfig, devices } from '@playwright/test'

if (process.env.RESEARCHHUB_E2E_ISOLATED !== "1" || !process.env.RESEARCHHUB_API_TARGET) {
  throw new Error("Run python -m scripts.test_frontend from the repository root to protect your main database.")
}

export default defineConfig({
  testDir: './tests',
  timeout: 60_000,
  expect: { timeout: 12_000 },
  fullyParallel: false,
  workers: 1,
  reporter: 'list',
  use: {
    ...devices['Desktop Chrome'],
    baseURL: 'http://127.0.0.1:4173',
    launchOptions: process.env.RESEARCHHUB_CHROMIUM ? { executablePath: process.env.RESEARCHHUB_CHROMIUM } : {},
    trace: 'retain-on-failure',
  },
  webServer: {
    command: 'npm run preview',
    url: 'http://127.0.0.1:4173',
    reuseExistingServer: false,
    timeout: 30_000,
  },
})
