import { useEffect, useState } from 'react'
import useAnchorRect from '../hooks/useAnchorRect'
import { CloseIcon } from './Icons'

const STORAGE_KEY     = 'varense_has_seen_first_result'
const AUTO_DISMISS_MS = 8000
const ANCHOR_SELECTOR = '[data-tour="sharpe-card"]'
const POPOVER_WIDTH   = 250
const ROOM_BELOW      = 110   // the popover's height and gap

export default function FirstResultCallout() {
  const [visible, setVisible] = useState(false)
  const rect = useAnchorRect(ANCHOR_SELECTOR, visible)

  useEffect(() => {
    if (localStorage.getItem(STORAGE_KEY)) return
    // Small delay lets the Dashboard cards finish laying out first.
    const t = setTimeout(() => setVisible(true), 350)
    return () => clearTimeout(t)
  }, [])

  const dismiss = () => {
    localStorage.setItem(STORAGE_KEY, 'true')
    setVisible(false)
  }

  // On a phone the card starts below the fold. Wait for it, so the time is not
  // spent (and the callout not marked as seen) where nobody can see it.
  const inView = !!rect && rect.top >= 60 && rect.bottom <= window.innerHeight - 8
  useEffect(() => {
    if (!inView) return
    const t = setTimeout(dismiss, AUTO_DISMISS_MS)
    return () => clearTimeout(t)
  }, [inView])

  if (!visible || !inView) return null

  const left = Math.max(8, Math.min(rect.left, window.innerWidth - POPOVER_WIDTH - 8))
  const side = rect.bottom + ROOM_BELOW <= window.innerHeight
    ? { top: rect.bottom + 8 }
    : { bottom: window.innerHeight - rect.top + 8 }

  return (
    <div className="popover" role="status" style={{ position: 'fixed', ...side, left, zIndex: 400, width: POPOVER_WIDTH }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 10 }}>
        <div>
          <span style={{ color: 'var(--text-1)', fontWeight: 500 }}>This is your Sharpe ratio.</span>{' '}
          Above <span className="num">1.0</span> means you're being paid well for the risk you're taking.
        </div>
        <button type="button" className="btn-icon" onClick={dismiss} aria-label="Dismiss"><CloseIcon size={10} /></button>
      </div>
    </div>
  )
}
