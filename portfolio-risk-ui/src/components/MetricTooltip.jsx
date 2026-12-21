import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { metricExplanations } from '../content/metricExplanations'
import { supportsHover } from '../lib/pointer'

const POPOVER_WIDTH = 280
const GAP = 8

// Turns a metric's label into a button that explains it. Hover shows the
// popover on desktop; tap, Enter or Space toggles it, and Escape or a click
// anywhere else closes it.
//
// The popover renders through a portal into document.body, positioned with
// viewport-fixed coordinates computed from the trigger's own bounding rect.
// It can't just be position:absolute inside the trigger — several pages wrap
// their content in a container with overflow:hidden (App.jsx's <main>), which
// silently clips a relatively-positioned popover whenever the label sits near
// that container's edge.
//
// supportsHover lives in lib/pointer.js, not here — only bind the hover
// handlers below on devices that actually support hover (see that module's
// comment for why), so touch is left to the click-toggle alone.

export default function MetricTooltip({ metricKey, children }) {
  const [open, setOpen] = useState(false)
  const [coords, setCoords] = useState(null)
  const triggerRef = useRef(null)
  const popoverId = useId()

  const explanation = metricExplanations[metricKey]

  const updatePosition = () => {
    if (!triggerRef.current) return
    const rect = triggerRef.current.getBoundingClientRect()
    const spaceBelow = window.innerHeight - rect.bottom
    const placement = spaceBelow < 100 ? 'top' : 'bottom'
    let left = rect.left + rect.width / 2 - POPOVER_WIDTH / 2
    left = Math.max(8, Math.min(left, window.innerWidth - POPOVER_WIDTH - 8))
    setCoords({
      left,
      placement,
      y: placement === 'bottom' ? rect.bottom + GAP : window.innerHeight - rect.top + GAP,
    })
  }

  useLayoutEffect(() => {
    if (open) updatePosition()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])

  useEffect(() => {
    if (!open) return
    const handleOutside = e => {
      if (triggerRef.current && !triggerRef.current.contains(e.target)) setOpen(false)
    }
    const handleKeydown = e => { if (e.key === 'Escape') setOpen(false) }
    document.addEventListener('click', handleOutside)
    document.addEventListener('keydown', handleKeydown)
    window.addEventListener('scroll', updatePosition, true)
    window.addEventListener('resize', updatePosition)
    return () => {
      document.removeEventListener('click', handleOutside)
      document.removeEventListener('keydown', handleKeydown)
      window.removeEventListener('scroll', updatePosition, true)
      window.removeEventListener('resize', updatePosition)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])

  if (!explanation) return <>{children}</>

  return (
    <>
      <button
        type="button"
        ref={triggerRef}
        className="term"
        aria-expanded={open}
        aria-describedby={open ? popoverId : undefined}
        {...(supportsHover ? {
          onMouseEnter: () => setOpen(true),
          onMouseLeave: () => setOpen(false),
        } : {})}
        onClick={e => { e.stopPropagation(); setOpen(o => !o) }}
      >
        {children}
      </button>

      {open && coords && createPortal(
        <div
          id={popoverId}
          role="tooltip"
          className="popover"
          style={{
            position: 'fixed',
            [coords.placement === 'bottom' ? 'top' : 'bottom']: coords.y,
            left: coords.left,
            zIndex: 9999,
            width: POPOVER_WIDTH,
          }}
        >
          {explanation}
        </div>,
        document.body
      )}
    </>
  )
}
