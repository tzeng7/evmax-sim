import { expect, test } from '@playwright/test'
import type { Page, Route } from '@playwright/test'
import { integrityCritical, mockApi } from './mockApi'

// The health chip polls GET /api/integrity, and each poll can rerun the whole
// sweep on the server. It must poll only while the tab is visible, one request
// at a time, and the "Probe Pinnacle" toggle must always reach the server.

const POLL_MS = 90_000

/** Fake the tab's visibility the way a browser reports it: visibilitychange, plus focus on return. */
async function setHidden(page: Page, hidden: boolean) {
  await page.evaluate((h) => {
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => h })
    document.dispatchEvent(new Event('visibilitychange'))
    if (!h) window.dispatchEvent(new Event('focus'))
  }, hidden)
}

let queries: string[] = []
let held: Route[] = []
let hold = false

test.beforeEach(async ({ page }) => {
  queries = []
  held = []
  hold = false
  await page.clock.install()
  await mockApi(page)
  await page.route('**/api/integrity*', async (route) => {
    queries.push(new URL(route.request().url()).search)
    if (hold) held.push(route)
    else await route.fulfill({ json: integrityCritical })
  })
  await page.goto('/')
  await expect(page.getByTitle('System integrity')).toBeVisible()
  queries = [] // drop the initial load (doubled by StrictMode in dev)
})

test('polls while visible, not while hidden, and once on becoming visible', async ({ page }) => {
  await page.clock.runFor(POLL_MS)
  await expect.poll(() => queries.length).toBe(1)

  await setHidden(page, true)
  await page.clock.runFor(10 * POLL_MS)
  expect(queries.length, 'requests during 15 hidden minutes').toBe(1)

  await setHidden(page, false)
  await expect.poll(() => queries.length).toBe(2)
  await page.clock.runFor(POLL_MS - 1000)
  expect(queries.length, 'focus + visibilitychange send one request').toBe(2)
  await page.clock.runFor(1000)
  await expect.poll(() => queries.length).toBe(3)
})

test('a slow response is never overlapped by the timer or a tab switch', async ({ page }) => {
  hold = true
  await page.clock.runFor(POLL_MS)
  await expect.poll(() => held.length).toBe(1)
  await page.clock.runFor(2 * POLL_MS)
  await setHidden(page, true)
  await setHidden(page, false)
  await page.clock.runFor(POLL_MS)
  expect(queries.length).toBe(1)

  hold = false
  const done = page.waitForResponse('**/api/integrity*')
  await held[0].fulfill({ json: integrityCritical })
  await (await done).finished()
  await page.clock.runFor(POLL_MS)
  await expect.poll(() => queries.length).toBe(2)
})

test('toggling the Pinnacle probe during a pending request sends the probe', async ({ page }) => {
  await page.getByTitle('System integrity').click()
  hold = true
  await page.clock.runFor(POLL_MS)
  await expect.poll(() => queries).toEqual([''])

  hold = false
  const aborted = page.waitForEvent('requestfailed', (r) => r.url().endsWith('/api/integrity'))
  await page.getByRole('checkbox', { name: /Probe Pinnacle/ }).check()
  await expect.poll(() => queries).toEqual(['', '?check_pinnacle=true'])
  await aborted // the older answer can no longer overwrite the probe's
  await expect(page.getByText('Integrity endpoint unavailable')).toHaveCount(0)
})
