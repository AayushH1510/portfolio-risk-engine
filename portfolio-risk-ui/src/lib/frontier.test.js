import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { contrast } from './corrColor.js'
import { RAMP, efficientBoundary, frontierInsight, rampAt, weightRows } from './frontier.js'

const plain = html => html.replace(/<[^>]+>/g, '')

// A cloud like the real ones: an efficient upper branch, plus mixes with the
// volatile low-return asset that run out to the right and down.
function cloud(seed = 3) {
  let s = seed
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647)
  const vols = []
  const returns = []
  for (let i = 0; i < 5000; i++) {
    const v = 0.15 + rnd() * 0.25
    const peak = 0.25
    const top = v < peak ? 0.02 + (v - 0.15) * 2.1 : 0.23 - (v - peak) * 1.4
    vols.push(v)
    returns.push(top - rnd() * 0.12)
  }
  return { vols, returns }
}

function assertEfficient(curve, vols, returns) {
  assert.ok(curve.length >= 2)
  for (let i = 1; i < curve.length; i++) {
    assert.ok(curve[i].v > curve[i - 1].v, 'volatility rises')
    assert.ok(curve[i].r > curve[i - 1].r, 'return rises: no lower branch')
  }
  assert.equal(curve[0].v, Math.min(...vols), 'starts at the minimum-variance point')
  assert.equal(curve.at(-1).r, Math.max(...returns), 'ends at the highest return')
  // No simulated mix sits above the curve.
  for (let i = 0; i < vols.length; i++) {
    const v = vols[i]
    if (v < curve[0].v || v > curve.at(-1).v) continue
    const k = curve.findIndex(p => p.v >= v)
    const a = curve[Math.max(0, k - 1)]
    const c = curve[k]
    const onLine = c.v === a.v ? c.r : a.r + ((v - a.v) / (c.v - a.v)) * (c.r - a.r)
    assert.ok(returns[i] <= onLine + 1e-9, 'every mix on or under the curve')
  }
}

test('the boundary is only the efficient upper branch and rises monotonically', () => {
  const { vols, returns } = cloud()
  assertEfficient(efficientBoundary(vols, returns), vols, returns)
})

test('the boundary is monotonic on the committed real-shape fixture', () => {
  const ef = JSON.parse(readFileSync(new URL('../../scripts/fixtures/analyse-full.json', import.meta.url))).efficient_frontier
  assertEfficient(efficientBoundary(ef.vols, ef.returns), ef.vols, ef.returns)
})

test('the boundary handles degenerate clouds', () => {
  assert.deepEqual(efficientBoundary([], []), [])
  assert.deepEqual(efficientBoundary([0.2], [0.1]), [{ v: 0.2, r: 0.1 }])
  // the lowest-risk mix is also the best: a single point
  assert.equal(efficientBoundary([0.1, 0.2, 0.3], [0.3, 0.2, 0.1]).length, 1)
})

test('every colour on the Sharpe ramp reaches 3:1 on --surface-2', () => {
  const card = [0.19, 0.01, 55]
  for (let t = 0; t <= 1.0001; t += 0.01) assert.ok(contrast(rampAt(t), card) >= 3, `t=${t.toFixed(2)}`)
  assert.deepEqual(rampAt(0.5), RAMP[1])
})

test('frontierInsight reads right when you are already optimal, behind, or every Sharpe is negative', () => {
  const rows = weightRows(['AAPL', 'MSFT', 'GOOGL'], [0.34, 0.33, 0.33], { AAPL: 0.05, MSFT: 0.15, GOOGL: 0.8 }, { AAPL: 0.4, MSFT: 0.5, GOOGL: 0.1 })
  const best = { sharpe: 1.42, vol: 0.25, ret: 0.4 }
  const minVar = { vol: 0.18, ret: 0.12 }

  const behind = frontierInsight({ yourSharpe: 0.91, yourVol: 0.21, best, minVar, rows, n: 5000 })
  assert.match(plain(behind.text), /best of the 5,000 simulated mixes has a Sharpe ratio of 1\.42, against 0\.91 for yours/)
  assert.match(plain(behind.text), /raise GOOGL from 33% to 80%/)
  assert.match(plain(behind.text), /more risk than yours \(25\.0% against 21\.0% volatility\)/)
  assert.equal(behind.tone, 'warning')

  const there = frontierInsight({ yourSharpe: 1.42, yourVol: 0.25, best, minVar, rows, n: 5000 })
  assert.match(plain(there.text), /^Your mix is as efficient as the best/)
  assert.equal(there.tone, 'neutral')

  const negative = frontierInsight({ yourSharpe: -1.2, yourVol: 0.6, best: { sharpe: -0.4, vol: 0.5, ret: -0.2 }, minVar, rows, n: 5000 })
  assert.match(plain(negative.text), /even the best has a negative Sharpe ratio/)
  assert.match(plain(negative.text), /less risk than yours/)

  assert.match(frontierInsight({ best: null }).text, /not enough/)
  for (const s of [-2, 0, 1, 5]) assert.notEqual(frontierInsight({ yourSharpe: s, best, minVar, rows }).tone, 'good')
})

test('weightRows lines up the three mixes by ticker', () => {
  const rows = weightRows(['A', 'B'], [0.6, 0.4], { B: 0.7, A: 0.3 }, { A: 0.5 })
  assert.deepEqual(rows[0], { ticker: 'A', yours: 0.6, optimal: 0.3, minVar: 0.5, change: 0.3 - 0.6 })
  assert.equal(rows[1].minVar, null)
})
