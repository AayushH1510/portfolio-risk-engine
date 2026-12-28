import { useRef } from 'react'
import tokens from '../../../design/tokens.json'
import { hero } from '../../content/landing'
import crash from '../../content/home/crashes.json'
import { useSmokeField } from '../../hooks/useSmokeField'
import { prefersReducedMotion } from '../../lib/pointer'
import Figure from '../Figure'
import { linePath } from './lines'

// ── The 2008 line ───────────────────────────────────────────────────────────
const { points, last, peak, low, back } = crash.line
// The plot runs from $10,000 (y 0) to the low (y 100) and is stretched to whatever height
// the first screen has left. The labels sit outside it, above and below, so they keep
// their size (--above and --below in site.css).
const lowValue = points.find(p => p[0] === low)[1]
// The peak is at 0 and the last day at 1000. Earlier days are negative: how many of
// them show depends on --peak, the peak's place across the page (site.css).
const x = day => ((day - peak) / (last - peak)) * 1000
const first = points[0][0]
const y = v => ((10000 - v) / (10000 - lowValue)) * 100
const between = (a, b) => points.filter(([day]) => day >= a && day <= b).map(([day, v]) => [x(day), y(v)])
const BEFORE = between(first, peak), FALL = between(peak, low), CLIMB = between(low, last)
const UNDER = `${linePath(between(peak, back))}Z`
const across = day => `${x(day) / 10}%`

export function CrashChart({ progress = 1 }) {
  const { start, low: bottom, back: even, description } = hero.chart
  const stroke = { strokeLinejoin: 'round', vectorEffect: 'non-scaling-stroke' }
  // How far each part has got when the whole line, from its first day, is `progress` across.
  const part = (from, to) => Math.min(1, Math.max(0, (first + progress * (last - first) - from) / (to - from)))
  return (
    <div className="home-crash-chart"><div className="home-crash-plot">
      <svg viewBox="0 0 1000 100" preserveAspectRatio="none" role="img" aria-label={description} fill="none">
        <path d={`M${x(first)} 0H1000`} stroke="rgb(246 241 234 / 0.2)" strokeDasharray="4 5" vectorEffect="non-scaling-stroke" />
        <path d={UNDER} fill="rgb(224 85 90 / 0.10)" opacity={part(low, back)} />
        <path d={linePath(BEFORE, part(first, peak))} stroke="var(--text-1)" strokeWidth="2" {...stroke} />
        <path d={linePath(CLIMB, part(low, last))} stroke="var(--text-1)" strokeWidth="2" {...stroke} />
        <path d={linePath(FALL, part(peak, low))} stroke="var(--loss)" strokeWidth="2.5" {...stroke} />
      </svg>
      <div aria-hidden="true">
        <div className="home-crash-start" style={{ left: across(peak) }}><span className="num"><Figure>{start[0]}</Figure></span> <span>{start[1]}</span></div>
        <div className="home-crash-low" style={{ left: across(low) }}>
          <div className="num"><Figure>{bottom[0]}</Figure></div>
          <div><span className="home-tall">{bottom[1]} </span>{bottom[2]}</div>
        </div>
        <div className="home-crash-back" style={{ right: `${100 - x(back) / 10}%` }}><span>{even[0]}</span> <span>{even[1]}</span></div>
      </div>
    </div></div>
  )
}

export default function Hero({ value, onChange, onSubmit, error, inputRef }) {
  const canvasRef = useRef(null)
  useSmokeField(canvasRef, { ...tokens.smoke, reducedMotion: prefersReducedMotion() })

  return (
    <header id="top" className="site-hero">
      <div className="site-smoke" aria-hidden="true"><canvas ref={canvasRef} /></div>

      <div id="start" className="site-wrap home-hero-copy">
        <h1 className="type-displayXL">{hero.headline.map((line, i) => <span key={line}>{i > 0 && ' '}{line}</span>)}</h1>
        <p className="home-lead">{hero.lead}</p>
        <form className="home-form" onSubmit={onSubmit} noValidate>
          <label htmlFor="home-tickers" className="visually-hidden">{hero.inputLabel}</label>
          <input
            id="home-tickers"
            ref={inputRef}
            className="num"
            value={value}
            onChange={e => onChange(e.target.value)}
            autoComplete="off"
            autoCapitalize="characters"
            autoCorrect="off"
            spellCheck="false"
            enterKeyHint="go"
            aria-invalid={!!error}
            aria-describedby="home-tickers-error"
          />
          <button type="submit" className="btn-primary home-go">{hero.action}</button>
          <span>{hero.note}</span>
        </form>
        <p id="home-tickers-error" className="home-error" role="alert">{error}</p>
      </div>

      <figure className="home-crash">
        <CrashChart />
        <figcaption className="site-wrap">{hero.chart.caption}</figcaption>
      </figure>
    </header>
  )
}
