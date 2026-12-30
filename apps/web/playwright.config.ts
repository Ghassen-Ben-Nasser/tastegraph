import { defineConfig, devices } from "@playwright/test";

/**
 * E2E against a running stack. Default target is the compose stack (`make up && make seed`):
 *   pnpm -C apps/web exec playwright test
 * Frontend-only run against the schema-typed mock API (starts both servers itself):
 *   E2E_MOCK=1 pnpm -C apps/web exec playwright test
 */
const mock = process.env.E2E_MOCK === "1";
const webPort = Number(process.env.E2E_WEB_PORT ?? 3100);
const apiPort = Number(process.env.MOCK_API_PORT ?? 8100);
const baseURL = process.env.E2E_BASE_URL ?? (mock ? `http://localhost:${webPort}` : "http://localhost:3000");

export default defineConfig({
  testDir: "./e2e",
  testMatch: "**/*.spec.ts",
  // Visual baselines (visual.spec.ts) are committed, per OS and device project, and kept small.
  snapshotPathTemplate: "{testDir}/__screenshots__/{platform}/{projectName}/{arg}{ext}",
  fullyParallel: true,
  // The real API rate-limits per client IP, and every worker shares one IP: parallel workers
  // drain the bucket and the app sees 429s a real visitor never would. One worker on the real
  // stack; the mock API has no limiter. Override with E2E_WORKERS.
  workers: process.env.E2E_WORKERS ? Number(process.env.E2E_WORKERS) : mock ? undefined : 1,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  timeout: 60_000,
  expect: { timeout: 10_000 },
  use: {
    baseURL,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [
    { name: "desktop-chromium", use: { ...devices["Desktop Chrome"] } },
    { name: "mobile-chromium", use: { ...devices["Pixel 7"] } },
  ],
  webServer: mock
    ? [
        {
          command: `node e2e/mock-api.mts`,
          url: `http://localhost:${apiPort}/v1/health`,
          env: { MOCK_API_PORT: String(apiPort) },
          reuseExistingServer: false,
          stdout: "pipe",
        },
        {
          command: `pnpm exec next dev -p ${webPort}`,
          url: `http://localhost:${webPort}`,
          env: { NEXT_PUBLIC_API_URL: `http://localhost:${apiPort}` },
          reuseExistingServer: false,
          timeout: 120_000,
        },
      ]
    : undefined,
});
