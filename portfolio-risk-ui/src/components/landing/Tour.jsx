import { useEffect, useRef, useState } from 'react'
import { inside } from '../../content/landing'
import { WhenNear, lazyChart } from './Lazy'

const DashboardPreview = lazyChart(() => import('./DashboardPreview'))
const { steps } = inside

const STAGE = 1240      // the preview is always laid out this wide, then scaled
const PHONE = 620       // frames narrower than this zoom in on the active part
const PAD = 5           // from a part to its ring, on screen

// The box around every element of a part, in the stage's own unscaled pixels.
function measure(stage) {
  const s = stage.getBoundingClientRect()
  const k = s.width / STAGE
  const parts = steps.map((_, i) => {
    const boxes = [...stage.querySelectorAll(`[data-part="${i}"]`)].map(el => el.getBoundingClientRect())
    if (!boxes.length) return null
    const left = Math.min(...boxes.map(b => b.left)), top = Math.min(...boxes.map(b => b.top))
    const right = Math.max(...boxes.map(b => b.right)), bottom = Math.max(...boxes.map(b => b.bottom))
    return { x: (left - s.left) / k, y: (top - s.top) / k, w: (right - left) / k, h: (bottom - top) / k }
  })
  return parts.every(Boolean) ? { height: s.height / k, parts } : null
}

const clamp = (v, min, max) => Math.max(min, Math.min(v, max))

export default function Tour() {
  const [step, setStep] = useState(0)
  const [layout, setLayout] = useState(null)
  const [frame, setFrame] = useState({ width: 0, height: 0 })
  const frameRef = useRef(null)
  const stageRef = useRef(null)

  useEffect(() => {
    const update = () => {
      setFrame({ width: frameRef.current.clientWidth, height: frameRef.current.clientHeight })
      setLayout(measure(stageRef.current))
    }
    const observer = new ResizeObserver(update)
    observer.observe(frameRef.current)
    observer.observe(stageRef.current)
    let live = true
    document.fonts?.ready.then(() => live && update())
    return () => { live = false; observer.disconnect() }
  }, [])

  const zoomed = frame.width > 0 && frame.width < PHONE
  const part = layout?.parts[step]
  let scale = frame.width / STAGE, x = 0, y = 0
  if (zoomed && part) {
    // Fill the frame with the part, but never so small it can't be read: a part that
    // is still too wide shows its left side, where its figure is.
    scale = clamp(Math.min(frame.width / (part.w + 28), frame.height / (part.h + 28)), 0.62, 1)
    const place = (start, size, room, whole) => {
      const at = size * scale + 2 * 12 <= room ? (room - size * scale) / 2 - start * scale : 12 - start * scale
      return clamp(at, room - whole * scale, 0)
    }
    x = place(part.x, part.w, frame.width, STAGE)
    y = place(part.y, part.h, frame.height, layout.height)
  }

  const dots = layout ? steps.map((s, i) => {
    const p = layout.parts[i]
    let left = x + (p.x + p.w * s.dot[0]) * scale
    const top = y + (p.y + p.h * s.dot[1]) * scale
    if (zoomed && i === step) left = Math.min(left, frame.width - 26)
    return { left, top, shown: !zoomed || i === step }
  }) : []

  const last = step === steps.length - 1
  return (
    <section id="inside" className="site-section">
      <div className="site-wrap">
        <h2 className="type-displayM">{inside.heading}</h2>
        <p className="home-body home-inside-intro">{inside.body}</p>
      </div>
      <div className="home-tour">
        <div className="home-tour-frame" ref={frameRef} style={layout && !zoomed ? { aspectRatio: `${STAGE} / ${layout.height}` } : undefined}>
          <p className="visually-hidden">{inside.description}</p>
          <div ref={stageRef} className="home-tour-stage" inert="" aria-hidden="true" style={{ width: STAGE, transform: `translate(${x}px, ${y}px) scale(${scale})` }}>
            <WhenNear><DashboardPreview /></WhenNear>
          </div>
          {part && (
            <div className="home-tour-ring" aria-hidden="true" style={{
              left: x + part.x * scale - PAD, top: y + part.y * scale - PAD, width: part.w * scale + 2 * PAD, height: part.h * scale + 2 * PAD,
            }} />
          )}
          {dots.map((d, i) => d.shown && (
            <button key={i} type="button" className="home-tour-dot" aria-pressed={i === step} aria-label={`${i + 1}. ${steps[i].title}`} style={{ left: d.left, top: d.top }} onClick={() => setStep(i)}>
              <span className="num">{i + 1}</span>
            </button>
          ))}
        </div>
        <div className="home-tour-side">
          {/* Every step's text takes the same space, so the panel fits the longest. */}
          <div className="home-tour-text">
            {steps.map(s => <TourText key={s.title} step={s} ghost />)}
            <div aria-live="polite"><TourText step={steps[step]} /></div>
          </div>
          <div className="home-tour-next">
            <button type="button" className="btn-outline btn-md" onClick={() => setStep(last ? 0 : step + 1)}>{last ? 'Start again' : 'Next'}</button>
            <span className="num">{step + 1} / {steps.length}</span>
          </div>
        </div>
      </div>
    </section>
  )
}

function TourText({ step, ghost }) {
  return (
    <div className={ghost ? 'home-tour-ghost' : undefined}>
      <h3 className="type-headingL">{step.title}</h3>
      <p>{step.what}</p>
      <p>{step.why}</p>
    </div>
  )
}
