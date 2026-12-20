import { useState, useEffect, useLayoutEffect } from 'react'

const STORAGE_KEY = 'varense_has_visited'
const POPOVER_WIDTH = 236

const STEPS = [
  { anchor: '[data-tour="stocks"]',       text: 'Add your stocks here' },
  { anchor: '[data-tour="weights"]',      text: 'Set how much of each you own' },
  { anchor: '[data-tour="period"]',       text: 'Pick your time period' },
  { anchor: '[data-tour="run-analysis"]', text: 'Click here to see your risk' },
]

export default function OnboardingTour({ onActiveChange }) {
  const [visible, setVisible] = useState(false)
  const [step, setStep]       = useState(0)
  const [rect, setRect]       = useState(null)

  // Only ever run for a first-time visitor.
  useEffect(() => {
    if (!localStorage.getItem(STORAGE_KEY)) setVisible(true)
  }, [])

  // All four anchors live inside the sidebar — on a narrow viewport it's a
  // closed-by-default drawer, so App.jsx needs to know the tour has started
  // (to open it) and keep it open for the tour's duration (suppressing the
  // drawer's own close-on-Run-Analysis, since step 4's anchor *is* that
  // button).
  useEffect(() => {
    onActiveChange?.(visible)
  }, [visible, onActiveChange])

  // Track the current step's anchor position, and keep it in sync on resize.
  useLayoutEffect(() => {
    if (!visible) return
    const measure = () => {
      const el = document.querySelector(STEPS[step].anchor)
      setRect(el ? el.getBoundingClientRect() : null)
    }
    measure()
    window.addEventListener('resize', measure)
    return () => window.removeEventListener('resize', measure)
  }, [visible, step])

  const finish = () => {
    localStorage.setItem(STORAGE_KEY, 'true')
    setVisible(false)
  }

  const next = () => {
    if (step === STEPS.length - 1) finish()
    else setStep(s => s + 1)
  }

  if (!visible || !rect) return null

  const isLast = step === STEPS.length - 1
  const top    = Math.min(rect.top + rect.height / 2, window.innerHeight - 90)
  // Same horizontal clamp as MetricTooltip.jsx — without it, a drawer that
  // covers most of the viewport pushes rect.right at or past the screen
  // edge and this popover would render off-screen.
  const left   = Math.max(8, Math.min(rect.right + 16, window.innerWidth - POPOVER_WIDTH - 8))

  return (
    <div className="popover" role="status" style={{ position: 'fixed', top, left, transform: 'translateY(-50%)', zIndex: 999, width: POPOVER_WIDTH, padding: '14px 16px' }}>
      <div className="label">Step {step + 1} of {STEPS.length}</div>
      <div style={{ margin: '6px 0 14px', fontSize: 13, color: 'var(--text-1)' }}>{STEPS[step].text}</div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <button type="button" className="btn-quiet btn-sm" onClick={finish}>Skip</button>
        <button type="button" className="btn-outline btn-sm" onClick={next}>{isLast ? 'Got it' : 'Next'}</button>
      </div>
    </div>
  )
}
