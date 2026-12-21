// Monte Carlo data for the tab: the fan chart bands, the final values and the
// sentences about them. Pure functions, tested in monteCarlo.test.js.
import { EMPTY, fmtInt, fmtMoney, fmtMoneyFull, fmtPct, isNum } from './format.js'

const QS = [5, 25, 50, 75, 95]

// Per-day percentile bands { p5, p25, p50, p75, p95 }. The API sends them
// over all simulations (percentile_bands). An older API only sends a sample
// of paths, so they are worked out from that, by the same rank rule.
export function mcBands(mc) {
  const sent = mc?.percentile_bands
  if (sent?.p50?.length) return sent
  const paths = mc?.all_paths
  if (paths?.length && paths[0]?.length) {
    const n = paths.length
    const days = paths[0].length
    const out = Object.fromEntries(QS.map(q => [`p${q}`, new Array(days)]))
    const col = new Array(n)
    for (let d = 0; d < days; d++) {
      for (let i = 0; i < n; i++) col[i] = paths[i][d]
      col.sort((a, b) => a - b)
      for (const q of QS) out[`p${q}`][d] = col[Math.min(n - 1, Math.floor((q / 100) * n))]
    }
    return out
  }
  if (mc?.percentile_50?.length) return { p5: mc.percentile_5, p50: mc.percentile_50, p95: mc.percentile_95 }
  return null
}

// Every simulated final value, or the sampled paths' last values.
export function mcFinals(mc) {
  if (mc?.final_values?.length) return mc.final_values
  return (mc?.all_paths ?? []).map(p => p[p.length - 1]).filter(isNum)
}

// "62%", or one decimal near the ends ("0.4%"), and never a rounded 0% or
// 100% for something that is merely rare or near certain.
export function chanceText(p) {
  if (!isNum(p)) return null
  if (p <= 0) return '0%'
  if (p >= 1) return '100%'
  const digits = p < 0.01 || p > 0.99 ? 1 : 0
  const text = fmtPct(p, { digits })
  if (text === '0.0%') return 'under 0.1%'
  if (text === '100.0%') return 'over 99.9%'
  return text
}

const lossTone = (v, start) => (isNum(v) && isNum(start) && v < start ? 'bad' : 'neutral')

// The tab's five metric cards. Every value reads "—" while there is no result.
export function mcCards(mc) {
  const start = mc?.portfolio_value
  const { p5_final: p5, p50_final: p50, p95_final: p95, prob_profit: pp, prob_loss_10pct: p10, n_simulations: n } = mc ?? {}
  const change = isNum(p50) && isNum(start) && start ? p50 / start - 1 : null
  return [
    {
      key: 'median_outcome', label: 'Median final value',
      value: fmtMoney(p50), title: fmtMoneyFull(p50), tone: lossTone(p50, start),
      sub: `${fmtPct(change, { signed: true })} on ${fmtMoney(start)}`,
    },
    { key: 'chance_of_profit', label: 'Chance of profit', value: chanceText(pp) ?? EMPTY, sub: `of ${fmtInt(n)} simulated years` },
    { key: 'chance_of_loss', label: 'Chance of 10% loss', value: chanceText(p10) ?? EMPTY, sub: 'Ending 10% or more below the start' },
    { key: 'bad_year', label: 'Bad year · 5th', value: fmtMoney(p5), title: fmtMoneyFull(p5), tone: lossTone(p5, start), sub: '1 year in 20 ends lower' },
    { key: 'good_year', label: 'Good year · 95th', value: fmtMoney(p95), title: fmtMoneyFull(p95), tone: lossTone(p95, start), sub: '1 year in 20 ends higher' },
  ]
}

const b = s => `<strong>${s}</strong>`

// The insight under the fan chart. HTML, built only from numbers.
//   tone: 'bad' when the middle outcome is a loss, 'warning' when a 10% loss
//   is likely, otherwise 'neutral' (never 'good': mint is for interaction).
export function mcInsight(mc) {
  const start = mc?.portfolio_value
  const { prob_profit: pp, prob_loss_10pct: p10, p5_final: p5, p50_final: p50, p95_final: p95 } = mc ?? {}
  const n = isNum(mc?.n_simulations) ? fmtInt(mc.n_simulations) : null
  if (!isNum(start) || !isNum(p50)) return { tone: 'neutral', text: 'There are not enough simulated outcomes to summarise.' }

  const years = n ? `the ${n} simulated years` : 'the simulated years'
  const parts = []
  if (isNum(pp)) {
    if (pp <= 0) parts.push(`${b('None')} of ${years} ended above the starting ${fmtMoney(start)}.`)
    else if (pp >= 1) parts.push(`${b('Every one')} of ${years} ended above the starting ${fmtMoney(start)}.`)
    else parts.push(`${b(chanceText(pp))} of ${years} ended above the starting ${fmtMoney(start)}.`)
  }

  const change = p50 - start
  const changePct = start ? Math.abs(change / start) : 0
  if (fmtMoney(Math.abs(change)) === '$0' || changePct < 0.0005) {
    parts.push(`The middle outcome is ${b(fmtMoney(p50))}, about where it started.`)
  } else {
    parts.push(`The middle outcome is ${b(fmtMoney(p50))}, a ${change > 0 ? 'gain' : 'loss'} of ${b(fmtMoney(Math.abs(change)))} (${fmtPct(changePct)}).`)
  }

  if (isNum(p5) && isNum(p95)) parts.push(`A bad year (5th percentile) ends near ${b(fmtMoney(p5))}; a good year (95th) near ${b(fmtMoney(p95))}.`)

  if (isNum(p10) && p10 >= 1) parts.push(`${b('Every')} simulated year loses 10% or more.`)
  else if (isNum(p10) && p10 >= 0.2) parts.push(`There is a ${b(`${chanceText(p10)} chance`)} of losing 10% or more: make sure you could hold through that.`)

  parts.push('Simulations replay past behaviour; they do not predict the future.')
  const tone = change < 0 && changePct >= 0.0005 ? 'bad' : isNum(p10) && p10 >= 0.2 ? 'warning' : 'neutral'
  return { tone, text: parts.join(' ') }
}
