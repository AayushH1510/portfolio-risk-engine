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
// The plot runs from $10,000 (y 0) to the low (y 100), stretched to .hero-line's box in
// site.css. The 5 above y 0 is for the days that end higher than $10,000.
const lowValue = points.find(p => p[0] === low)[1]
// The peak is at 0 and the last day at 1000. Earlier days are negative.
const x = day => ((day - peak) / (last - peak)) * 1000
const first = points[0][0]
const y = v => ((10000 - v) / (10000 - lowValue)) * 100
const between = (a, b) => points.filter(([day]) => day >= a && day <= b).map(([day, v]) => [x(day), y(v)])
const BEFORE = between(first, peak), FALL = between(peak, low), CLIMB = between(low, last)
const UNDER = `${linePath(between(peak, back))}Z`
const VIEW_X = x(first)
const across = day => `${((x(day) - VIEW_X) / (1000 - VIEW_X)) * 100}%`

// The line runs behind the headline, faint until it is past the words (the mask in site.css).
export function CrashChart({ progress = 1 }) {
  const { start, low: bottom, back: even, description } = hero.chart
  const stroke = { strokeLinejoin: 'round', strokeLinecap: 'round', vectorEffect: 'non-scaling-stroke' }
  // How far each part has got when the whole line, from its first day, is `progress` across.
  const part = (from, to) => Math.min(1, Math.max(0, (first + progress * (last - first) - from) / (to - from)))
  return (
    <div className="hero-line">
      <svg viewBox={`${VIEW_X} -5 ${1000 - VIEW_X} 105`} preserveAspectRatio="none" role="img" aria-label={description} fill="none">
        {/* Clear at the top, where the area has no line of its own to end on. */}
        <linearGradient id="hero-fall" gradientUnits="userSpaceOnUse" x1="0" x2="0" y1="0" y2="100">
          <stop offset="0.1" stopColor="rgb(224 85 90)" stopOpacity="0" />
          <stop offset="0.5" stopColor="rgb(224 85 90)" stopOpacity="0.05" />
          <stop offset="1" stopColor="rgb(224 85 90)" stopOpacity="0.17" />
        </linearGradient>
        <path d={UNDER} fill="url(#hero-fall)" opacity={part(low, back)} />
        <path d={linePath(BEFORE, part(first, peak))} stroke="rgb(246 241 234 / 0.8)" strokeWidth="2" {...stroke} />
        <path d={linePath(CLIMB, part(low, last))} stroke="rgb(246 241 234 / 0.8)" strokeWidth="2" {...stroke} />
        <path d={linePath(FALL, part(peak, low))} stroke="var(--loss)" strokeWidth="2.5" {...stroke} />
      </svg>
      <div aria-hidden="true">
        <div className="hero-peak" style={{ left: across(peak) }}><span className="num"><Figure>{start[0]}</Figure></span> <span>{start[1]}</span></div>
        <div className="hero-low" style={{ left: across(low) }}><span className="num"><Figure>{bottom[0]}</Figure></span> {bottom[1]}</div>
        <div className="hero-back" style={{ right: `${100 - parseFloat(across(back))}%` }}><span>{even[0]}</span> <span>{even[1]}</span></div>
      </div>
    </div>
  )
}

export default function Hero({ value, onChange, onSubmit, error, inputRef }) {
  const canvasRef = useRef(null)
  useSmokeField(canvasRef, { ...tokens.smoke, reducedMotion: prefersReducedMotion() })

  return (
    <header id="top" className="site-hero">
      <div className="site-smoke" aria-hidden="true"><canvas ref={canvasRef} /></div>

      <div id="start" className="home-hero-copy">
        <div className="hero-stage type-displayXL">
          <h1>{hero.headline.map((line, i) => <span key={line}>{i > 0 && ' '}{line}</span>)}</h1>
          <CrashChart />
        </div>
        <p className="home-lead">{hero.lead[0]} <span>{hero.lead[1]}</span></p>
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
        <p className="hero-caption">{hero.chart.caption}</p>
      </div>
    </header>
  )
}
