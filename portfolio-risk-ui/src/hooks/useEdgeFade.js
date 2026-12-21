import { useEffect } from 'react'

// Writes data-fade ("start", "end", "both" or "none") on a horizontally
// scrolling row, so CSS can fade only the sides that hide more content.
export default function useEdgeFade(ref) {
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const update = () => {
      const start = el.scrollLeft > 1
      const end = el.scrollLeft + el.clientWidth < el.scrollWidth - 1
      el.dataset.fade = start && end ? 'both' : start ? 'start' : end ? 'end' : 'none'
    }
    update()
    el.addEventListener('scroll', update, { passive: true })
    const observer = new ResizeObserver(update)
    observer.observe(el)
    return () => {
      el.removeEventListener('scroll', update)
      observer.disconnect()
    }
  }, [ref])
}
