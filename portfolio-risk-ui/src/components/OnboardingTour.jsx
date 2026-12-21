import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import useAnchorRect from '../hooks/useAnchorRect'
import useOverlay from '../hooks/useOverlay'

const STORAGE_KEY = 'varense_has_visited'
const EDGE = 8   // least gap to the edge of the screen
const RING = 10  // how far the highlight sits outside its target
const GAP  = 12  // highlight to popover

const STEPS = [
  { anchor: '[data-tour="stocks"]',       text: 'Add your stocks here' },
  { anchor: '[data-tour="weights"]',      text: 'Set how much of each you own' },
  { anchor: '[data-tour="period"]',       text: 'Pick your time period' },
  { anchor: '[data-tour="run-analysis"]', text: 'Click here to see your risk' },
]

const clamp = (v, min, max) => Math.max(min, Math.min(v, max))

// Beside the target when there is room, otherwise below it, otherwise above.
function place(ring, { width, height }) {
  const [vw, vh] = [window.innerWidth, window.innerHeight]
  const x = clamp(ring.left, EDGE, vw - width - EDGE)
  if (ring.left + ring.width + GAP + width <= vw - EDGE) {
    return { left: ring.left + ring.width + GAP, top: clamp(ring.top + ring.height / 2 - height / 2, EDGE, vh - height - EDGE) }
  }
  const below = ring.top + ring.height + GAP
  return { left: x, top: below + height <= vh - EDGE ? below : Math.max(EDGE, ring.top - GAP - height) }
}

export default function OnboardingTour({ onActiveChange }) {
  // Only ever run for a first-time visitor.
  const [visible, setVisible] = useState(() => !localStorage.getItem(STORAGE_KEY))
  const [step, setStep]       = useState(0)
  const [size, setSize]       = useState({ width: 0, height: 0 })
  const popoverRef = useRef(null)
  const { anchor, text } = STEPS[step]
  const isLast = step === STEPS.length - 1
  const rect = useAnchorRect(anchor, visible)

  // All four targets are in the sidebar, which is a closed drawer on a narrow
  // screen. App opens it for the length of the tour.
  useEffect(() => { onActiveChange?.(visible) }, [visible, onActiveChange])

  // Bring the target into view inside the sidebar. Its own scroll position only:
  // scrollIntoView() would move the clipped app frame too.
  useLayoutEffect(() => {
    if (!visible) return
    const el = document.querySelector(anchor)
    const scroller = el?.closest('.sidebar-scroll')
    if (!scroller) return
    const [a, s] = [el.getBoundingClientRect(), scroller.getBoundingClientRect()]
    const pad = RING + 8
    if (a.top - pad < s.top) scroller.scrollTop += a.top - pad - s.top
    else if (a.bottom + pad > s.bottom) scroller.scrollTop += Math.min(a.bottom + pad - s.bottom, a.top - pad - s.top)
  }, [visible, anchor])

  const ready = visible && !!rect
  useLayoutEffect(() => {
    const el = popoverRef.current
    if (ready && el) setSize({ width: el.offsetWidth, height: el.offsetHeight })
  }, [ready, step])

  const finish = () => {
    localStorage.setItem(STORAGE_KEY, 'true')
    setVisible(false)
  }
  useOverlay(ready, popoverRef, finish)

  // The last step points at the real button, so pressing that ends the tour too.
  const finishRef = useRef(finish)
  useEffect(() => { finishRef.current = finish })
  useEffect(() => {
    if (!visible || !isLast) return
    const el = document.querySelector(anchor)
    const done = () => finishRef.current()
    el?.addEventListener('click', done)
    return () => el?.removeEventListener('click', done)
  }, [visible, isLast, anchor])

  if (!ready) return null

  const ring = { top: rect.top - RING, left: rect.left - RING, width: rect.width + RING * 2, height: rect.height + RING * 2 }

  return (
    <>
      <div className="tour-ring" style={ring} aria-hidden="true" />
      <div ref={popoverRef} className="popover tour" role="dialog" aria-label="Quick tour" style={size.width ? place(ring, size) : { opacity: 0 }}>
        <div aria-live="polite">
          <div className="label">Step <span className="num">{step + 1}</span> of <span className="num">{STEPS.length}</span></div>
          <p>{text}</p>
        </div>
        <div className="tour-actions">
          <button type="button" className="btn-quiet btn-sm" onClick={finish}>Skip</button>
          <button type="button" className="btn-outline btn-sm" data-autofocus onClick={() => (isLast ? finish() : setStep(s => s + 1))}>{isLast ? 'Got it' : 'Next'}</button>
        </div>
      </div>
    </>
  )
}
