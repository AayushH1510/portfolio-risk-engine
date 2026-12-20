import { useState, useEffect, useLayoutEffect } from 'react'
import { CloseIcon } from './Icons'

const STORAGE_KEY      = 'varense_has_seen_first_result'
const AUTO_DISMISS_MS  = 8000
const ANCHOR_SELECTOR  = '[data-tour="sharpe-card"]'
const POPOVER_WIDTH    = 250

export default function FirstResultCallout() {
  const [visible, setVisible] = useState(false)
  const [rect, setRect]       = useState(null)

  useEffect(() => {
    if (localStorage.getItem(STORAGE_KEY)) return
    // Small delay lets the Dashboard cards finish laying out first.
    const t = setTimeout(() => setVisible(true), 350)
    return () => clearTimeout(t)
  }, [])

  useLayoutEffect(() => {
    if (!visible) return
    const el = document.querySelector(ANCHOR_SELECTOR)
    if (el) setRect(el.getBoundingClientRect())
  }, [visible])

  useEffect(() => {
    if (!visible) return
    const t = setTimeout(dismiss, AUTO_DISMISS_MS)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [visible])

  const dismiss = () => {
    localStorage.setItem(STORAGE_KEY, 'true')
    setVisible(false)
  }

  if (!visible || !rect) return null

  // Same horizontal clamp as MetricTooltip.jsx — at a narrow single-column
  // mobile layout, a Sharpe card sitting anywhere past ~140px from the
  // right edge would otherwise push this callout off-screen.
  const left = Math.max(8, Math.min(rect.left, window.innerWidth - POPOVER_WIDTH - 8))

  return (
    <div className="popover" role="status" style={{ position: 'fixed', top: rect.bottom + 8, left, zIndex: 400, width: POPOVER_WIDTH }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 10 }}>
        <div>
          <span style={{ color: 'var(--text-1)', fontWeight: 500 }}>This is your Sharpe ratio.</span>{' '}
          Above 1.0 means you're being paid well for the risk you're taking.
        </div>
        <button type="button" className="btn-icon" onClick={dismiss} aria-label="Dismiss"><CloseIcon size={10} /></button>
      </div>
    </div>
  )
}
