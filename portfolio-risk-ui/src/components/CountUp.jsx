import { useEffect, useRef, useState } from 'react'
import { isNum, splitUnit } from '../lib/format'
import { prefersReducedMotion } from '../lib/pointer'

const DURATION_MS = 600

// A number that counts up to `value` over 600ms when it first appears, and
// from the old value to the new one after another run. `format` turns every
// frame into text, so a missing value is simply its "—". Screen readers get
// the final value only. dimUnit sets the trailing unit ("/100") dimmer.
export default function CountUp({ value, format, dimUnit = false }) {
  const [shown, setShown] = useState(prefersReducedMotion() || !isNum(value) ? value : 0)
  const shownRef = useRef(shown)

  useEffect(() => {
    const show = v => { shownRef.current = v; setShown(v) }
    const from = isNum(shownRef.current) ? shownRef.current : 0
    if (!isNum(value) || from === value || prefersReducedMotion()) { show(value); return }
    let frame
    const start = performance.now()
    const tick = now => {
      const t = Math.min(1, Math.max(0, (now - start) / DURATION_MS))
      show(t === 1 ? value : from + (value - from) * (1 - Math.pow(1 - t, 3)))
      if (t < 1) frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [value])

  const [text, unit] = dimUnit ? splitUnit(format(shown)) : [format(shown), '']
  return (
    <>
      <span className="visually-hidden">{format(value)}</span>
      <span aria-hidden="true">{text}{unit && <span className="unit">{unit}</span>}</span>
    </>
  )
}
