// The three charts of "What else can you ask it?", in one lazily loaded file.
import { ask } from '../../content/landing'
import data from '../../content/home/ask.json'
import { SAMPLE } from '../../content/sampleData'
import Figure from '../Figure'
import { linePath } from './lines'

const { frontier, histogram } = data
const { growth } = SAMPLE

// One path of zero-length strokes per step: round caps make them dots that keep
// their size however the chart is stretched.
const dotPath = list => {
  let d = ''
  for (let i = 0; i < list.length; i += 2) d += `M${list[i]} ${list[i + 1]}h0`
  return d
}
const DOTS = frontier.dots.map(dotPath)

function Mark({ at, side, color, label }) {
  return (
    <div className="home-mark" data-side={side} style={{ left: `${at.x * 100}%`, top: `${(1 - at.y) * 100}%`, '--mark': color }}>
      <div><strong>{label[0]}</strong><br /><span className="num"><Figure>{label[1]}</Figure></span> a year</div>
    </div>
  )
}

function Mix() {
  const { best, yours, description } = ask.mix
  return (
    <>
      <svg className="home-svg" viewBox={`0 0 ${frontier.grid[0]} ${frontier.grid[1]}`} preserveAspectRatio="none" role="img" aria-label={description} fill="none" strokeLinecap="round">
        {DOTS.map((d, i) => <path key={i} d={d} stroke="var(--text-1)" strokeOpacity={0.16 + i * 0.12} strokeWidth="2.4" vectorEffect="non-scaling-stroke" />)}
      </svg>
      <Mark at={frontier.best} side="left" color="var(--text-1)" label={best} />
      <Mark at={frontier.yours} side="left" color="var(--caution)" label={yours} />
    </>
  )
}

const all = growth.flatMap(p => [p.portfolio, p.benchmark])
const lo = Math.min(...all), hi = Math.max(...all)
const line = key => growth.map((p, i) => [(i / (growth.length - 1)) * 1000, 990 - ((p[key] - lo) / (hi - lo)) * 980])
const YOU = line('portfolio'), MARKET = line('benchmark')

function Market({ progress = 1 }) {
  const { you, benchmark, description } = ask.market
  const stroke = { strokeLinejoin: 'round', vectorEffect: 'non-scaling-stroke' }
  return (
    <>
      <svg className="home-svg" viewBox="0 0 1000 1000" preserveAspectRatio="none" role="img" aria-label={description} fill="none">
        <path d={linePath(MARKET, progress)} stroke="var(--text-3)" strokeWidth="1.5" strokeDasharray="5 4" {...stroke} />
        <path d={linePath(YOU, progress)} stroke="var(--text-1)" strokeWidth="2" {...stroke} />
      </svg>
      <dl className="home-key">
        <div data-you=""><dd className="num"><Figure>{you[0]}</Figure></dd><dt>{you[1]}</dt></div>
        <div><dd className="num"><Figure>{benchmark[0]}</Figure></dd><dt>{benchmark[1]}</dt></div>
      </dl>
    </>
  )
}

const { counts, losing } = histogram
const most = Math.max(...counts)
const bars = (from, to) => counts.slice(from, to).map((n, i) => (n ? `M${from + i + 0.06} ${most}V${most - n}h0.88V${most}Z` : '')).join('')
const LOSING = bars(0, losing), REST = bars(losing)

function Day() {
  const { figure, description } = ask.day
  return (
    <>
      <svg className="home-svg" viewBox={`0 0 ${counts.length} ${most}`} preserveAspectRatio="none" role="img" aria-label={description}>
        <path d={REST} fill="rgb(246 241 234 / 0.34)" />
        <path d={LOSING} fill="var(--loss)" />
      </svg>
      <div className="home-day"><div className="num">{figure[0]}</div>{figure[1]}</div>
    </>
  )
}

const CHARTS = { mix: Mix, market: Market, day: Day }
export default function AskChart({ name }) {
  const Chart = CHARTS[name]
  return <Chart />
}
