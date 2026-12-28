import { Suspense, lazy, useEffect, useRef, useState } from 'react'

// A chart below the first screen. If its file can't be fetched the space stays
// empty, rather than taking the page down.
export const lazyChart = load => lazy(() => load().catch(() => ({ default: () => null })))

// Renders its children once they are within two screens of the view, and keeps them.
// The box needs its height from CSS, so nothing below it moves.
export function WhenNear({ children, ...rest }) {
  const ref = useRef(null)
  const [near, setNear] = useState(false)
  useEffect(() => {
    if (near) return
    const observer = new IntersectionObserver(([entry]) => entry.isIntersecting && setNear(true), { rootMargin: '200% 0px' })
    observer.observe(ref.current)
    return () => observer.disconnect()
  }, [near])
  return <div ref={ref} {...rest}>{near && <Suspense fallback={null}>{children}</Suspense>}</div>
}
