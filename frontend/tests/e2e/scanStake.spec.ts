import { expect, test } from '@playwright/test'
import { gap, mockApi } from './mockApi'

// A shadow row shows the stake it would carry if its lane were live, never $0
// (owner decision 2026-12-08). A gate-zeroed row (venue firewall / bankroll-
// venue scope) has kelly_fraction 0 and its pre-zero Kelly in
// shadow_kelly_fraction; it must show the same stake as a live row of that Kelly.
test('gate-zeroed shadow row shows its would-be stake, not $0', async ({ page }) => {
  await mockApi(page, {
    '/api/scan': {
      gaps: [
        gap(1, { kelly_fraction: 0.03 }),
        gap(2, {
          venue: 'polymarket_us', market_id: 'polymarket_us:aec-cbb-x-2026-11-20',
          event_title: 'Shadow Row vs Example (game 2)',
          mode: 'shadow', kelly_fraction: 0, shadow_kelly_fraction: 0.03,
        }),
      ],
      markets_fetched: 10, markets_matched: 2, sectors: ['ncaab'],
    },
  })
  await page.goto('/')
  await page.getByRole('button', { name: 'Scan', exact: true }).click()
  const row = (title: string) => page.locator('.mkt').filter({ hasText: title })
  const liveStake = row('Southern Illinois Salukis vs Liberty Flames (game 1)').locator('.act-s')
  const shadowRow = row('Shadow Row vs Example (game 2)')
  await expect(liveStake).toBeVisible()
  const liveText = (await liveStake.textContent())!.trim()
  expect(liveText).not.toMatch(/^\$0(\.00)?$/)
  await expect(shadowRow.locator('.act-s')).toHaveText(liveText)

  // Still not loggable as a bet.
  await page.getByRole('button', { name: 'Dismiss' }).click()
  await shadowRow.locator('.act').click()
  const ticket = page.getByRole('complementary', { name: 'Order ticket' })
  await expect(ticket.getByText("This play is in shadow mode, so it can't be logged as a bet.")).toBeVisible()
})
