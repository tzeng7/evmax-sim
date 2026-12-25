import { expect, test } from '@playwright/test'
import { evPctAt, pinnacleProb } from '../../src/lib/orderMath'

test('evPctAt matches the scanner EV net of the taker fee', () => {
  // Polymarket US taker 0.0695·p·(1−p): blend 0.454 at a 0.41 ask ≈ +6.37% (the dashboard showed +6.3%).
  expect(evPctAt(0.454, 0.41, 'polymarket_us', false)!).toBeCloseTo(6.37, 1)
  // The ask equal to the sharp price is a loss of the fee alone.
  const atSharp = evPctAt(0.41, 0.41, 'polymarket_us', false)!
  expect(atSharp).toBeLessThan(0)
  expect(atSharp).toBeCloseTo(-3.94, 1)
  // Kalshi taker 0.07 is a little dearer than PolyUS at the same price.
  expect(evPctAt(0.5, 0.45, 'kalshi', false)!).toBeLessThan(evPctAt(0.5, 0.45, 'polymarket_us', false)!)
  // The maker fee is lower, so the same fill is worth more.
  expect(evPctAt(0.5, 0.45, 'kalshi', true)!).toBeGreaterThan(evPctAt(0.5, 0.45, 'kalshi', false)!)
})

test('evPctAt rejects prices outside (0, 1)', () => {
  expect(evPctAt(0.5, 0, 'kalshi', false)).toBeNull()
  expect(evPctAt(0.5, 1, 'kalshi', false)).toBeNull()
})

test('pinnacleProb hides stand-in anchors and missing prices', () => {
  expect(pinnacleProb({ sharp_true_prob: 0.41, model_sources: 'elo+form+sharp' })).toBe(0.41)
  expect(pinnacleProb({ sharp_true_prob: 0.41, model_sources: 'ncaaw_efficiency+soft_anchor' })).toBeNull()
  expect(pinnacleProb({ sharp_true_prob: 0.41, model_sources: 'model_anchor' })).toBeNull()
  expect(pinnacleProb({ sharp_true_prob: null, model_sources: 'sharp' })).toBeNull()
  expect(pinnacleProb({ sharp_true_prob: 0, model_sources: 'sharp' })).toBeNull()
  expect(pinnacleProb({ model_sources: 'sharp' })).toBeNull()
})
