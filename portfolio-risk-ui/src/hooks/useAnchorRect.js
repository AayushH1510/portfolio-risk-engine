import { useLayoutEffect, useState } from 'react'

const SAME = ['top', 'left', 'width', 'height']

// Where an element is on screen, for a popover that points at it. Checked once a
// frame while active, because the anchor moves for reasons no single event
// covers: the sidebar sliding in, its own scrolling, fonts arriving, a resize.
// Only a real change re-renders.
export default function useAnchorRect(selector, active) {
  const [rect, setRect] = useState(null)
  useLayoutEffect(() => {
    if (!active) return
    let frame
    const measure = () => {
      const r = document.querySelector(selector)?.getBoundingClientRect() ?? null
      setRect(prev => (prev && r && SAME.every(k => Math.abs(prev[k] - r[k]) < 0.5) ? prev : r))
      frame = requestAnimationFrame(measure)
    }
    measure()
    return () => { cancelAnimationFrame(frame); setRect(null) }
  }, [selector, active])
  return rect
}
