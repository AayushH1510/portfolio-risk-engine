import { useEffect, useRef } from 'react'

const FOCUSABLE_SELECTOR = 'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'

// Open overlays, oldest first. Overlays can nest (the stock drawer opens over
// the sidebar on a phone), and only the top one answers Escape and Tab. The page
// is locked from the first one opening until the last one closes.
const stack = []
let unlockedOverflow = ''

// Behaviour shared by everything that covers the page (dialogs, both drawers,
// full-screen charts, the tour): no scrolling behind it, Tab kept inside, Escape
// to close, and focus moved in on opening and back to where it was on closing.
//
// `containerRef` points at the element to keep focus in. The first control in it
// takes focus, or the one marked data-autofocus.
export default function useOverlay(active, containerRef, onClose) {
  // Through a ref, so an onClose that changes on every render doesn't re-run
  // the effect below and pull focus back to the first control mid-typing.
  const onCloseRef = useRef(onClose)
  useEffect(() => { onCloseRef.current = onClose })

  useEffect(() => {
    if (!active) return

    const self = {}
    const previouslyFocused = document.activeElement
    if (!stack.length) {
      unlockedOverflow = document.body.style.overflow
      document.body.style.overflow = 'hidden'
    }
    stack.push(self)

    const container = containerRef.current
    const firstControl = (el) => el?.querySelector('[data-autofocus]') ?? el?.querySelector(FOCUSABLE_SELECTOR)
    const target = firstControl(container) ?? container
    // The drawer is still off screen here; scrolling to it would shift the page.
    target?.focus({ preventScroll: true })

    const handleKeydown = (e) => {
      if (stack[stack.length - 1] !== self) return
      if (e.key === 'Escape') {
        onCloseRef.current?.()
        return
      }
      if (e.key !== 'Tab') return
      const list = containerRef.current?.querySelectorAll(FOCUSABLE_SELECTOR)
      if (!list || list.length === 0) return
      const first = list[0]
      const last  = list[list.length - 1]
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault(); last.focus()
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault(); first.focus()
      }
    }
    document.addEventListener('keydown', handleKeydown)

    return () => {
      document.removeEventListener('keydown', handleKeydown)
      stack.splice(stack.indexOf(self), 1)
      if (!stack.length) document.body.style.overflow = unlockedOverflow
      // A full-screen chart is rebuilt as it moves in and out of its portal, so
      // the button that opened it is gone: its new copy takes the focus.
      const rebuilt = containerRef.current && containerRef.current !== container
      const returnTo = rebuilt ? firstControl(containerRef.current) : previouslyFocused
      returnTo?.focus?.({ preventScroll: true })
    }
  }, [active, containerRef])
}
