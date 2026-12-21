// Ranking and text for the Valuation tab. The score is price-to-sales divided
// by revenue growth, so a holding without positive growth, a fund, or one whose
// data did not load has none: it gets no rank and sorts last.
import { fmtRatio, isNum } from './format.js'

export const hasFundamentals = s => !!s && !s.error && !s.is_fund

// [{ ...stock, rank }], lowest score first. Equal scores share a rank.
// The unranked keep the order they came in.
export function rankHoldings(list) {
  const scoreOf = s => (hasFundamentals(s) && isNum(s.vg_score) ? s.vg_score : null)
  const scored = list.filter(s => scoreOf(s) != null).sort((x, y) => x.vg_score - y.vg_score)
  return [
    ...scored.map(s => ({ ...s, rank: 1 + scored.filter(o => o.vg_score < s.vg_score).length })),
    ...list.filter(s => scoreOf(s) == null).map(s => ({ ...s, rank: null })),
  ]
}

const strong = v => `<strong>${v}</strong>`
const names = list => (list.length < 2 ? list.join('') : `${list.slice(0, -1).join(', ')} and ${list[list.length - 1]}`)

export function valuationInsight(ranked) {
  const scored = ranked.filter(s => s.rank != null)
  const loaded = ranked.filter(hasFundamentals)
  const parts = []
  if (scored.length > 1) {
    const [low, high] = [scored[0], scored[scored.length - 1]]
    parts.push(low.vg_score === high.vg_score
      ? `All the ranked holdings score ${strong(fmtRatio(low.vg_score))}.`
      : `${strong(low.ticker)} costs the least for its growth, with a score of ${strong(fmtRatio(low.vg_score))}. ${strong(high.ticker)} costs the most, at ${strong(fmtRatio(high.vg_score))}.`)
  } else if (scored.length === 1) {
    parts.push(`Only ${strong(scored[0].ticker)} has a score, ${strong(fmtRatio(scored[0].vg_score))}, so there is nothing to rank it against.`)
  } else {
    parts.push('None of these holdings has a score, so there is no ranking.')
  }
  const group = (list, one, many) => { if (list.length) parts.push(`${names(list.map(s => s.ticker))} ${list.length === 1 ? one : many}.`) }
  if (scored.length) group(loaded.filter(s => s.rank == null), 'has no score: that needs sales data and growing revenue', 'have no score: that needs sales data and growing revenue')
  group(ranked.filter(s => s.error), 'did not load', 'did not load')

  const serious = loaded.filter(s => s.flags?.some(f => f.severity === 'high'))
  group(serious, 'carries at least one serious risk flag', 'each carry at least one serious risk flag')
  return { tone: serious.length ? 'warning' : 'neutral', text: parts.join(' ') }
}
