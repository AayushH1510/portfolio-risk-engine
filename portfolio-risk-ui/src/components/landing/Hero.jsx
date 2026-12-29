import { useEffect, useRef, useState } from 'react'
import tokens from '../../../design/tokens.json'
import { hero } from '../../content/landing'
import crash from '../../content/home/crashes.json'
import { useSmokeField } from '../../hooks/useSmokeField'
import { prefersReducedMotion } from '../../lib/pointer'
import Figure from '../Figure'
import { linePath } from './lines'
import { heroProgress, HERO_DRAW_MS, valueAt } from './heroDraw'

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
const BOX = { viewBox: `${VIEW_X} -5 ${1000 - VIEW_X} 105`, preserveAspectRatio: 'none', fill: 'none' }
const acrossX = at => `${((at - VIEW_X) / (1000 - VIEW_X)) * 100}%`
const across = day => acrossX(x(day))

const LINES = [[BEFORE, 'rgb(246 241 234 / 0.8)', 2], [CLIMB, 'rgb(246 241 234 / 0.8)', 2], [FALL, 'var(--loss)', 2.5]].map(([line, stroke, strokeWidth]) => ({ d: linePath(line), stroke, strokeWidth }))

// ── Its opening ─────────────────────────────────────────────────────────────
const at = day => (day - first) / (last - first)
const STOPS = { peak: at(peak), low: at(low) }
const NOTHING = 0, PEAK = 1, LOW = 2, BACK = 3, DONE = 4

// The whole line is painted once and uncovered from the left: a window slides in while the
// drawing inside it slides the other way and so stands still. The browser moves both without
// the page's help, so the line stays smooth on a phone that is busy with the smoke.
// Painting a longer line on every frame does not. A step every 50ms lands on every turn.
const STEPS = HERO_DRAW_MS / 50
const slide = sign => Array.from({ length: STEPS + 1 }, (_, i) => ({ transform: `translateX(${sign * (1 - heroProgress(i * 50, STOPS)) * 100}%)` }))
const WINDOW = slide(-1), INSIDE = slide(1)

// The red fills in behind the line as it goes, with a soft front edge.
const redUpTo = progress => {
  const front = x(first + progress * (last - first))
  return `linear-gradient(to right, #000 ${acrossX(front - 180 * (1 - progress) - 0.1)}, transparent ${acrossX(front)})`
}

// It draws once per visit: coming back from another page finds it finished, even if it
// was left halfway, or if the browser's back button loads the page afresh.
let drawn = typeof performance !== 'undefined' && performance.getEntriesByType?.('navigation')[0]?.type === 'back_forward'

// How far the opening has got, for the labels. It is DONE from the start under reduced
// motion, and when the page opens further down, where nobody would see it.
function useDraw(chart, figure) {
  const [stage, setStage] = useState(() => (drawn || prefersReducedMotion() || window.location.hash || window.scrollY > 200 ? DONE : NOTHING))
  const still = useRef(stage === DONE)
  useEffect(() => {
    if (still.current) return
    const [red, line] = chart.current.children
    const moves = [[line, WINDOW], [line.firstChild, INSIDE]].map(([el, steps]) => {
      const move = el.animate(steps, { duration: HERO_DRAW_MS, fill: 'both' })
      move.pause()
      return move
    })
    let frame, elapsed = 0, updated = -Infinity
    // Both on one clock, from wherever the opening had got to.
    const play = () => {
      const now = document.timeline.currentTime
      moves.forEach(move => { move.startTime = now - elapsed })
      frame = requestAnimationFrame(step)
    }
    const step = () => {
      elapsed = moves[0].currentTime
      if (elapsed >= HERO_DRAW_MS) {
        drawn = true
        document.removeEventListener('visibilitychange', onVisibility)
        return setStage(DONE)
      }
      frame = requestAnimationFrame(step)
      // The figure and the soft red edge need no more than 30 updates a second.
      if (elapsed - updated < 30) return
      updated = elapsed
      const progress = heroProgress(elapsed, STOPS)
      const day = first + progress * (last - first)
      setStage(progress < STOPS.peak ? NOTHING : progress < STOPS.low ? PEAK : day < back ? LOW : BACK)
      // The big figure is the line's own value on its way down.
      figure.current(day > peak && progress < STOPS.low ? valueAt(points, day) : null)
      if (progress > STOPS.peak) red.style.maskImage = red.style.webkitMaskImage = redUpTo(progress)
    }
    // A tab in the background holds the line back and never skips it.
    const onVisibility = () => {
      cancelAnimationFrame(frame)
      if (document.hidden) moves.forEach(move => move.pause())
      else play()
    }
    frame = requestAnimationFrame(play)
    document.addEventListener('visibilitychange', onVisibility)
    return () => {
      cancelAnimationFrame(frame)
      document.removeEventListener('visibilitychange', onVisibility)
      moves.forEach(move => move.cancel())
      drawn = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  // Once it is whole, nothing of the opening stays behind.
  useEffect(() => {
    if (stage !== DONE || still.current) return
    const [red, line] = chart.current.children
    for (const el of [line, line.firstChild]) el.getAnimations().forEach(move => move.cancel())
    red.style.maskImage = red.style.webkitMaskImage = ''
    figure.current(null)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [stage])
  return stage
}

// $4,260, or the line's value while it falls. On its own, so a new number redraws only itself.
function LowFigure({ show }) {
  const [value, setValue] = useState(null)
  show.current = setValue
  return <Figure>{value === null ? hero.chart.low[0] : `$${Math.round(value).toLocaleString('en-US')}`}</Figure>
}

// The line runs behind the headline, faint until it is past the words (the mask in site.css).
export function CrashChart() {
  const chart = useRef(null), figure = useRef(null)
  const stage = useDraw(chart, figure)
  const { start, low: bottom, back: even, description } = hero.chart
  const shown = from => ({ opacity: stage >= from ? 1 : 0 })
  return (
    <div className="hero-line">
      <div ref={chart} className={`hero-chart${stage === DONE ? '' : ' is-drawing'}`} role="img" aria-label={description}>
        <div>
          <svg {...BOX}>
            {/* Clear at the top, where the area has no line of its own to end on. */}
            <linearGradient id="hero-fall" gradientUnits="userSpaceOnUse" x1="0" x2="0" y1="0" y2="100">
              <stop offset="0.1" stopColor="rgb(224 85 90)" stopOpacity="0" />
              <stop offset="0.5" stopColor="rgb(224 85 90)" stopOpacity="0.05" />
              <stop offset="1" stopColor="rgb(224 85 90)" stopOpacity="0.17" />
            </linearGradient>
            <path d={UNDER} fill="url(#hero-fall)" />
          </svg>
        </div>
        <div>
          <div>
            <svg {...BOX}>
              {LINES.map(line => <path key={line.d} {...line} strokeLinejoin="round" strokeLinecap="round" vectorEffect="non-scaling-stroke" />)}
            </svg>
          </div>
        </div>
      </div>
      <div className="hero-labels" aria-hidden="true">
        <div className="hero-peak" style={{ left: across(peak), ...shown(PEAK) }}><span className="num"><Figure>{start[0]}</Figure></span> <span>{start[1]}</span></div>
        <div className="hero-low" style={{ left: across(low), ...shown(PEAK) }}><span className="num"><LowFigure show={figure} /></span> <span style={shown(LOW)}>{bottom[1]}</span></div>
        <div className="hero-back" style={{ right: `${100 - parseFloat(across(back))}%`, ...shown(BACK) }}><span>{even[0]}</span> <span>{even[1]}</span></div>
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
