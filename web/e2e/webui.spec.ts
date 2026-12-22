import { expect, test } from '@playwright/test';
import { startMockServer } from './mock-cinder-server.mjs';

test.describe('Cinder Embedded Web UI E2E', () => {
  test('renders offline-safe shell, theme switch, command palette, streaming chat + logprobs fork, Monitor, and Models', async ({
    page,
  }) => {
    const mock = await startMockServer({ port: 0 });
    const consoleErrors = [];
    const pageErrors = [];
    const failedRequests = [];

    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });
    page.on('requestfailed', (req) => {
      failedRequests.push(`${req.method()} ${req.url()} (${req.failure()?.errorText ?? 'failed'})`);
    });

    try {
      await page.goto(mock.url, { waitUntil: 'networkidle' });

      await expect(page.getByText('Cinder Workbench')).toBeVisible();
      await expect(page.getByTestId('model-pill')).toContainText('qwen3-32b-q4');

      // Theme toggle persists across reload
      await page.getByRole('button', { name: 'Toggle theme' }).click();
      await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
      await page.reload({ waitUntil: 'networkidle' });
      await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');

      // ⌘K Command Palette switches workspaces
      await page.keyboard.press('Meta+k');
      await expect(page.getByPlaceholder(/Jump to workspace/i)).toBeVisible();
      await page.getByRole('button', { name: /Go to Monitor/i }).click();
      await expect(page.getByRole('heading', { name: 'Monitor' })).toBeVisible();
      await page.getByRole('button', { name: /^Chat/i }).click();

      // Streaming chat + <think> + Logprobs token fork -> branch 2 / 2
      const composer = page.getByPlaceholder(/Message Cinder/i);
      await composer.fill('Explain heterogeneous routing');
      await composer.press('Enter');

      await expect(page.getByText('Hello from Cinder.')).toBeVisible();
      await expect(page.getByText('Thinking')).toBeVisible();

      await page.getByRole('tab', { name: 'Logprobs' }).click();
      await page.getByRole('button', { name: 'Hello' }).click();
      const completionsReq = page.waitForResponse(
        (res) => res.url().endsWith('/v1/completions') && res.status() === 200
      );
      await page.getByRole('button', { name: /Greetings/i }).click();
      await completionsReq;
      await expect(page.getByText('2 / 2')).toBeVisible();
      await page.getByRole('tab', { name: 'Chat' }).click();
      await expect(page.getByText('Greetings continued smoothly.')).toBeVisible();

      // Monitor workspace: Apple Silicon ⇄ TB5 ⇄ R9700 topology + /slots
      await page.getByRole('button', { name: /^Monitor/i }).click();
      await expect(page.getByText('L0..L19')).toBeVisible();
      await expect(page.getByText('L20..L39')).toBeVisible();
      await expect(page.getByText('AMD Radeon AI PRO R9700')).toBeVisible();
      await expect(page.getByText('#7')).toBeVisible();

      // Models workspace: Load / Unload confirmation + /api/pull NDJSON flow
      await page.getByRole('button', { name: /^Models/i }).click();
      await page.getByRole('button', { name: 'Load gemma3-12b-q4' }).click();
      await page.getByRole('button', { name: 'Confirm' }).click();
      await expect(page.getByRole('button', { name: 'Unload gemma3-12b-q4' })).toBeVisible();

      await page.getByPlaceholder(/org\/model/i).fill('Qwen/Qwen3-8B');
      await page.getByRole('button', { name: /^Pull$/i }).click();
      await expect(page.getByText(/100%/i)).toBeVisible();

      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
      expect(failedRequests).toEqual([]);
    } finally {
      await mock.close();
    }
  });

  test('enforces API key unlock gate when server is protected with --api-key', async ({
    page,
  }) => {
    const mock = await startMockServer({ port: 0, apiKey: 'test-key' });
    try {
      await page.goto(mock.url, { waitUntil: 'domcontentloaded' });
      await expect(page.getByText('Unlock Cinder API')).toBeVisible();

      const keyInput = page.getByLabel('API Key');
      await keyInput.fill('wrong-key');
      await page.getByRole('button', { name: 'Unlock' }).click();
      await expect(page.getByText(/Invalid API key/i)).toBeVisible();

      await keyInput.fill('test-key');
      await page.getByRole('button', { name: 'Unlock' }).click();
      await expect(page.getByText('Unlock Cinder API')).toBeHidden();
      await expect(page.getByTestId('model-pill')).toContainText('qwen3-32b-q4');
    } finally {
      await mock.close();
    }
  });
});
