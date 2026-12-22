import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './e2e',
  testMatch: '**/*.spec.ts',
  timeout: 30_000,
  retries: 0,
  use: {
    headless: true,
    viewport: { width: 1440, height: 900 },
  },
  reporter: [['list']],
});
