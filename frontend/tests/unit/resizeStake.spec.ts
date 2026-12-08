import { expect, test } from '@playwright/test'
import { displayKellyFraction, resizeStake } from '../../src/lib/resizeStake'

test('a live row sizes off its live Kelly', () => {
  expect(displayKellyFraction({ kelly_fraction: 0.02, shadow_kelly_fraction: 0.04 })).toBe(0.02)
})

test('a gate-zeroed shadow row shows its would-be stake, not $0', () => {
  const frac = displayKellyFraction({ kelly_fraction: 0, shadow_kelly_fraction: 0.03 })
  expect(frac).toBe(0.03)
  expect(resizeStake(frac, 500, 0.5, 0.5)).toBe(15)
})

test('no recorded Kelly stays $0', () => {
  expect(displayKellyFraction({ kelly_fraction: 0 })).toBe(0)
  expect(displayKellyFraction({ kelly_fraction: 0, shadow_kelly_fraction: null })).toBe(0)
})
