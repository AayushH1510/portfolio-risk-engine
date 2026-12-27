import { useMemo } from 'react'
import { next } from '../../content/landing'
import fan from '../../content/home/fan.json'
import { fmtMoneyFull, fmtPct } from '../../lib/format'
import Figure from '../Figure'
import { linePath, undelta } from './lines'

// One scale for all three scenarios, so switching shows the difference between them.
// The start sits 71% of the way down.
const TOP = 20800, BOTTOM = 5600
const y = v => ((TOP - v) / (TOP - BOTTOM)) * 1000
const path = deltas => undelta(deltas, fan.unit).map((v, i) => [(Math.min(i * fan.every, fan.last) / fan.last) * 1000, y(v)])

export default function FanChart({ scenario, progress = 1 }) {
  const { win, ends, losing, median, paths } = fan[scenario]
  const shape = useMemo(() => ({ median: path(median), paths: paths.map(path) }), [median, paths])
  const draw = list => list.map(p => linePath(p, progress)).join('')
  const line = { vectorEffect: 'non-scaling-stroke' }
  const years = fmtPct(win, { digits: 0 })
  const label = next.scenarios.find(s => s.value === scenario).label
  const [good, middle, bad] = ends.map(v => fmtMoneyFull(v))
  return (
    <>
      <svg className="home-svg home-fan-svg" viewBox="0 0 1000 1000" preserveAspectRatio="none" role="img" fill="none"
        aria-label={`Simulated years fanning out from ${fmtMoneyFull(fan.start)}. ${label}: ${years} of them made money. A good year ends at ${good}, the middle one at ${middle}, a bad year at ${bad}. Shown: ${paths.length} of the 1,000.`}>
        <path d={`M0 ${y(fan.start)}H1000`} stroke="rgb(246 241 234 / 0.3)" strokeDasharray="4 5" {...line} />
        <path d={draw(shape.paths.slice(losing))} stroke="rgb(246 241 234 / 0.24)" {...line} />
        <path d={draw(shape.paths.slice(0, losing))} stroke="rgb(224 85 90 / 0.5)" {...line} />
        <path d={linePath(shape.median, progress)} stroke="var(--text-1)" strokeWidth="3" {...line} />
      </svg>
      <div className="home-win" aria-live="polite"><div className="num">{years}</div>{next.win}</div>
      <div className="home-today"><span className="num"><Figure>{next.start[0]}</Figure></span> {next.start[1]}</div>
      {ends.map((v, i) => (
        <div key={next.ends[i]} className="home-end" data-middle={i === 1 || undefined} style={{ '--at': y(v) / 1000 }}>
          <div className="num" data-loss={v < fan.start || undefined}><Figure>{fmtMoneyFull(v)}</Figure></div>
          {next.ends[i]}
        </div>
      ))}
    </>
  )
}
