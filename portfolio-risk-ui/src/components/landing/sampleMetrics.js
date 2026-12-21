// The Dashboard's metric cards on the sample data. The previews' cards are narrower
// than the app's, so their notes are cut to one line: no card in a row is left with
// an empty strip below a longer neighbour's.
import { SAMPLE } from '../../content/sampleData'
import { getBenchmarkLabel } from '../../lib/benchmarks'
import { dashboardMetrics } from '../../lib/dashboard'
import { fmtPct } from '../../lib/format'

const { data } = SAMPLE
const NOTES = {
  annual_return: `${getBenchmarkLabel(data.benchmark)}: ${fmtPct(data.beta_alpha.benchmark_return)}`,
  volatility: 'Typical yearly swing',
  sortino_ratio: 'Downside swings only',
  max_drawdown: 'Largest fall',
  var_95: '1 day in 20 is worse',
  cvar_95: 'Their average loss',
  alpha: 'Yearly excess return',
}
const short = m => ({ ...m, sub: NOTES[m.key] ?? m.sub })
const { primary, secondary } = dashboardMetrics(data)

export const sampleMetrics = { primary: primary.map(short), secondary: secondary.map(short) }
