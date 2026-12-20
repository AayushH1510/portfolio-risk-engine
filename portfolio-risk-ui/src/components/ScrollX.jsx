import { useRef } from 'react'
import useEdgeFade from '../hooks/useEdgeFade'

// A row that scrolls sideways inside its card instead of squashing, with the
// carousel edge mask on whichever side hides more (DESIGN.md, Chips and carousels).
export default function ScrollX({ children, label }) {
  const ref = useRef(null)
  useEdgeFade(ref)
  return (
    <div ref={ref} className="scroll-x" role="region" aria-label={label} tabIndex={0}>
      {children}
    </div>
  )
}
