import { expect, test } from '@playwright/test'
import { gap, mockApi } from './mockApi'

// Each play shows Pinnacle's price and the models' pull separately, so a row
// whose ask sits at Pinnacle's price reads as a model-only edge (2026-12-09:
// NBA rows showed +3–6% edges that were entirely the models' pull).
test('a play shows Pinnacle, the models pull and the edge against Pinnacle alone', async ({ page }, info) => {
  await mockApi(page, {
    '/api/scan': {
      gaps: [
        gap(1, {
          event_title: 'Phoenix Suns vs Oklahoma City Thunder (game 1)', display_label: 'Suns ML',
          sector: 'nba', venue: 'polymarket_us', market_id: 'polymarket_us:aec-nba-phx-okc-2026-12-10',
          kalshi_price: 0.41, sharp_true_prob: 0.41, true_prob: 0.454, ev_pct: 6.3, mode: 'shadow',
        }),
        gap(2, { event_title: 'Anchored Row vs Example (game 2)', sharp_true_prob: 0.4, model_sources: 'ncaaw_efficiency+soft_anchor' }),
      ],
      markets_fetched: 10, markets_matched: 2, sectors: ['nba'],
    },
  })
  await page.goto('/')
  await page.getByRole('button', { name: 'Scan', exact: true }).click()
  const row = page.locator('.mkt').filter({ hasText: 'Phoenix Suns vs Oklahoma City Thunder (game 1)' })
  await expect(row).toBeVisible()
  await expect(row.locator('.tag-shadow')).toHaveText('shadow')
  const anchored = page.locator('.mkt').filter({ hasText: 'Anchored Row vs Example (game 2)' })

  if (info.project.name === 'layout-phone') {
    // Number columns are hidden on phones; the source line carries the split.
    await expect(row.locator('.mkt-src')).toHaveText('Pinnacle 41¢ · models +4.4¢ · vs Pinnacle alone −3.9%')
    await expect(anchored.locator('.mkt-src')).toHaveCount(0)
  } else {
    await expect(row.locator('.mkt-src')).toBeHidden()
    const nums = row.locator('.mkt-num')
    await expect(nums.nth(0).locator('.mkt-v')).toHaveText('41¢')
    await expect(nums.nth(1).locator('.mkt-x')).toHaveText('models +4.4¢')
    await expect(nums.nth(2).locator('.mkt-x')).toHaveText('Pin −3.9%')
    // A row anchored on a retail book never shows that price as Pinnacle.
    await expect(anchored.locator('.mkt-num').nth(0).locator('.mkt-v')).toHaveText('—')
  }
})
