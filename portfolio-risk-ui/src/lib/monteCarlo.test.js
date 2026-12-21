import test from 'node:test'
import assert from 'node:assert/strict'
import { chanceText, mcBands, mcFinals, mcInsight } from './monteCarlo.js'

const plain = html => html.replace(/<[^>]+>/g, '')
const mc = over => ({
  portfolio_value: 10000, n_simulations: 1000,
  prob_profit: 0.62, prob_loss_10pct: 0.12,
  p5_final: 8100, p50_final: 11200, p95_final: 15400,
  ...over,
})

test('chanceText never rounds a rare or near-certain event to 0% or 100%', () => {
  assert.equal(chanceText(0), '0%')
  assert.equal(chanceText(1), '100%')
  assert.equal(chanceText(0.004), '0.4%')
  assert.equal(chanceText(0.0004), 'under 0.1%')
  assert.equal(chanceText(0.9996), 'over 99.9%')
  assert.equal(chanceText(0.995), '99.5%')
  assert.equal(chanceText(0.62), '62%')
  assert.equal(chanceText(null), null)
})

test('mcInsight reads right at 0% and 100% chance of profit', () => {
  const none = plain(mcInsight(mc({ prob_profit: 0, prob_loss_10pct: 1, p5_final: 42, p50_final: 900, p95_final: 9000 })).text)
  assert.match(none, /^None of the 1,000 simulated years ended above the starting \$10,000\./)
  assert.match(none, /a loss of \$9,100 \(91\.0%\)/)
  assert.match(none, /Every simulated year loses 10% or more\./)
  assert.equal(mcInsight(mc({ prob_profit: 0, p50_final: 900 })).tone, 'bad')

  const all = mcInsight(mc({ prob_profit: 1, prob_loss_10pct: 0, p5_final: 10400, p50_final: 12000 }))
  assert.match(plain(all.text), /^Every one of the 1,000 simulated years ended above/)
  assert.doesNotMatch(plain(all.text), /10% or more/)
  assert.equal(all.tone, 'neutral')
})

test('mcInsight handles tiny and huge portfolios with the shared formatter', () => {
  const tiny = plain(mcInsight(mc({ portfolio_value: 50, p5_final: 31, p50_final: 52, p95_final: 80 })).text)
  assert.match(tiny, /starting \$50\./)
  assert.match(tiny, /a gain of \$2 \(4\.0%\)/)
  const huge = plain(mcInsight(mc({ portfolio_value: 10_000_000, p5_final: 42.15, p50_final: 1_284_330, p95_final: 98_400_000, prob_profit: 0.004, prob_loss_10pct: 0.991 })).text)
  assert.match(huge, /0\.4% of the 1,000/)
  assert.match(huge, /starting \$10M\./)
  assert.match(huge, /\$1\.28M, a loss of \$8\.72M \(87\.2%\)/)
  assert.match(huge, /near \$42; a good year \(95th\) near \$98\.4M/)
  assert.match(huge, /99\.1% chance of losing 10% or more/)
})

test('mcInsight: flat median, missing data, no mint tone', () => {
  assert.match(plain(mcInsight(mc({ p50_final: 10002 })).text), /about where it started/)
  assert.equal(mcInsight(null).tone, 'neutral')
  assert.match(mcInsight({}).text, /not enough/)
  for (const p of [0, 0.3, 0.7, 1]) assert.notEqual(mcInsight(mc({ prob_profit: p })).tone, 'good')
  assert.equal(mcInsight(mc({ prob_loss_10pct: 0.25 })).tone, 'warning')
})

test('mcBands prefers the sent bands and otherwise ranks the sampled paths', () => {
  const sent = { p5: [1], p25: [2], p50: [3], p75: [4], p95: [5] }
  assert.equal(mcBands({ percentile_bands: sent }), sent)
  const paths = Array.from({ length: 100 }, (_, i) => [100, 100 + i])
  const bands = mcBands({ all_paths: paths })
  assert.deepEqual(bands.p5, [100, 105])
  assert.deepEqual(bands.p50, [100, 150])
  assert.deepEqual(bands.p95, [100, 195])
  assert.ok(bands.p25[1] <= bands.p50[1] && bands.p50[1] <= bands.p75[1])
  assert.equal(mcBands({ percentile_5: [1], percentile_50: [2], percentile_95: [3] }).p25, undefined)
  assert.equal(mcBands(null), null)
})

test('mcFinals prefers every final value and falls back to path ends', () => {
  assert.deepEqual(mcFinals({ final_values: [1, 2], all_paths: [[0, 9]] }), [1, 2])
  assert.deepEqual(mcFinals({ all_paths: [[0, 9], [0, 7]] }), [9, 7])
  assert.deepEqual(mcFinals(undefined), [])
})
