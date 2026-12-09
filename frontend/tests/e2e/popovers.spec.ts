import { expect, test } from '@playwright/test'
import type { Locator, Page } from '@playwright/test'
import { integrityCritical, mockApi } from './mockApi'

// Every popup must open fully visible at every window size (see the layout-*
// projects in playwright.config.ts). Regression: the health popup was pinned
// `right: 0` to its chip; when the chip wrapped to the left of the header the
// panel ran ~320px off the left edge.

/**
 * Fails unless `panel` is entirely inside the viewport AND is the topmost
 * element at its four (inset) corners. The second check catches what a bounding
 * box cannot: clipping by an `overflow` ancestor and panels covered by others.
 */
async function expectFullyVisible(page: Page, panel: Locator) {
  await expect(panel).toBeVisible()
  const vp = page.viewportSize()!
  const box = (await panel.boundingBox())!
  const where = `panel box ${JSON.stringify(box)} in viewport ${vp.width}x${vp.height}`
  expect(box.x, where).toBeGreaterThanOrEqual(0)
  expect(box.y, where).toBeGreaterThanOrEqual(0)
  expect(box.x + box.width, where).toBeLessThanOrEqual(vp.width + 0.5)
  expect(box.y + box.height, where).toBeLessThanOrEqual(vp.height + 0.5)

  const hidden = await panel.evaluate((el) => {
    const r = el.getBoundingClientRect()
    // Probe just inside the rounded corner, not on the transparent curve.
    const radius = parseFloat(getComputedStyle(el).borderTopLeftRadius) || 0
    const inset = Math.min(radius + 3, r.width / 4, r.height / 4)
    const corners: [number, number][] = [
      [r.left + inset, r.top + inset], [r.right - inset, r.top + inset],
      [r.left + inset, r.bottom - inset], [r.right - inset, r.bottom - inset],
    ]
    return corners.filter(([x, y]) => {
      const hit = document.elementFromPoint(x, y)
      return !hit || !(el === hit || el.contains(hit))
    }).map(([x, y]) => `(${Math.round(x)},${Math.round(y)})`)
  })
  expect(hidden, `corners not showing the panel (clipped or covered): ${where}`).toEqual([])
}

let unmocked: string[] = []
let pageErrors: string[] = []

test.beforeEach(async ({ page }) => {
  pageErrors = []
  page.on('pageerror', (e) => pageErrors.push(e.message))
  ;({ unmocked } = await mockApi(page))
  await page.goto('/')
})

test.afterEach(() => {
  expect(pageErrors, 'uncaught errors in the page').toEqual([])
  expect(unmocked, 'API calls with no fixture in tests/e2e/mockApi.ts').toEqual([])
})

test('integrity health popup opens fully on screen', async ({ page }) => {
  const chip = page.getByTitle('System integrity')
  await expect(chip).toContainText('critical')
  await chip.click()
  const panel = page.getByRole('dialog', { name: 'Integrity checks' })
  await expectFullyVisible(page, panel)
  // Portalled outside the chip: clicking inside must not close it.
  await panel.getByText('Integrity', { exact: true }).click()
  await expect(panel).toBeVisible()
  // The first and the last check rows are reachable (the panel scrolls, it is not cut).
  await expect(panel.getByText('match_rate')).toBeVisible()
  await panel.getByText('drawdown').scrollIntoViewIfNeeded()
  await expect(panel.getByText('drawdown')).toBeVisible()
})

test('integrity popup lists only warning and critical checks', async ({ page }) => {
  const chip = page.getByTitle('System integrity')
  await expect(chip).toHaveText('1 critical · 3 warnings')
  await chip.click()
  const panel = page.getByRole('dialog', { name: 'Integrity checks' })
  await expect(panel.locator('.health-check')).toHaveText(['match_rate', 'state:tennis_surface', 'passthrough', 'drawdown'])
  await expect(panel.getByText('cadence')).toHaveCount(0)
  await expect(panel.getByText('1 other check OK')).toBeVisible()
})

test('integrity chip is hidden when every check is OK', async ({ page }) => {
  await page.unrouteAll()
  await mockApi(page, { '/api/integrity': { ...integrityCritical, status: 'ok', checks: [{ check: 'cadence', severity: 'ok', issues: [] }] } })
  await page.reload()
  await expect(page.getByRole('button', { name: 'Dashboard' })).toBeVisible()
  await expect(page.getByTitle('System integrity')).toHaveCount(0)
})

test('integrity chip is hidden when the endpoint fails', async ({ page }) => {
  await page.route('**/api/integrity', (r) => r.fulfill({ status: 500, json: {} }))
  await page.reload()
  await expect(page.getByRole('button', { name: 'Dashboard' })).toBeVisible()
  await expect(page.getByTitle('System integrity')).toHaveCount(0)
})

test('integrity popup stays on screen when the window shrinks while open', async ({ page }) => {
  await page.getByTitle('System integrity').click()
  const panel = page.getByRole('dialog', { name: 'Integrity checks' })
  await expect(panel).toBeVisible()
  const vp = page.viewportSize()!
  await page.setViewportSize({ width: Math.max(360, Math.round(vp.width * 0.6)), height: vp.height })
  await expectFullyVisible(page, panel)
})

test('Models / Sharp-only chips on plays open fully on screen', async ({ page }) => {
  await page.getByRole('button', { name: 'Scan', exact: true }).click()
  const chips = page.getByRole('button', { name: /^(Models \d+\/\d+|Sharp only)/ })
  await expect(chips.first()).toBeVisible()
  const n = await chips.count()
  expect(n).toBeGreaterThan(0)
  for (let i = 0; i < n; i++) {
    const chip = chips.nth(i)
    await chip.scrollIntoViewIfNeeded()
    await chip.click()
    const panel = page.getByRole('dialog', { name: 'Model diagnostics' })
    await expectFullyVisible(page, panel)
    // The panel lives in a portal outside the chip: a click inside it must not
    // count as an outside click.
    await panel.getByText('Blend inputs').click()
    await expect(panel).toBeVisible()
    await page.keyboard.press('Escape')
    await expect(panel).toHaveCount(0)
  }
})

test('sector filter menu opens fully on screen', async ({ page }) => {
  const toggle = page.locator('.sector-ms-toggle').first()
  await toggle.click()
  await expectFullyVisible(page, page.locator('.sector-ms-menu').first())
})

test('order ticket opens fully on screen and the page never scrolls sideways', async ({ page }) => {
  await page.getByRole('button', { name: 'Scan', exact: true }).click()
  const buy = page.locator('.book-list .act').first()
  await expect(buy).toBeVisible()
  // The scan toast is transient; take it out of the way so it cannot hide a corner.
  await page.getByRole('button', { name: 'Dismiss' }).click()
  await buy.click()
  const ticket = page.getByRole('complementary', { name: 'Order ticket' })
  await expect(ticket).toBeVisible()
  // Measure where the ticket settles, not mid slide-in.
  await ticket.evaluate((el) => Promise.all(el.getAnimations().map((a) => a.finished)))
  await expectFullyVisible(page, ticket)
  await expect(ticket.getByRole('button', { name: /Log bet placed|Log limit order/ })).toBeVisible()
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  expect(overflow, 'horizontal overflow in px').toBeLessThanOrEqual(0)
})
