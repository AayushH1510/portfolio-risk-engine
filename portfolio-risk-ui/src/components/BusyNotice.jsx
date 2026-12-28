import { useEffect, useRef, useState } from 'react'
import { fmtTime } from '../lib/format'
import { secondsUntil } from '../lib/rateLimit'

const SHARED = 'Prices come from a free market data plan, shared by everyone using Varense.'
const TITLE = {
  minute: 'Varense has reached its free data limit for this minute.',
  data: 'Varense has reached its free data limit for this minute.',
  day: 'Varense has used up its free market data for today.',
  visitor: 'That’s a lot of requests in a short time.',
  provider: 'The market data provider isn’t answering right now.',
}

// Shown instead of an error message when data ran out (lib/rateLimit.js makes `busy`).
// onRetry(auto) re-runs the same request. On the minute limit the notice calls it by itself
// when the countdown ends, once; after that, and in every other case, only the button does.
export default function BusyNotice({ busy, onRetry }) {
  return (
    <div role="status" className="insight" data-tone="caution" style={{ textAlign: 'left' }}>
      <div style={{ fontSize: 14, color: 'var(--text-1)' }}>{TITLE[busy.kind]}</div>
      <div className="insight-body">
        {busy.kind === 'minute' ? <>{SHARED} <Countdown busy={busy} onRetry={onRetry} /></>
          : busy.kind === 'day' ? `${SHARED} It resets at midnight UTC${busy.retryAt ? `, ${fmtTime(busy.retryAt)} your time` : ''}. Until then, only stocks someone has looked up recently will load.`
          : 'Your stocks are fine. Please try again in a minute.'}
      </div>
      <button type="button" className="btn-outline" style={{ marginTop: 12 }} onClick={() => onRetry(false)}>Try again</button>
    </div>
  )
}

function Countdown({ busy, onRetry }) {
  const [left, setLeft] = useState(() => secondsUntil(busy.retryAt))
  const retry = useRef(onRetry)
  useEffect(() => { retry.current = onRetry })

  useEffect(() => {
    const id = setInterval(() => {
      const seconds = secondsUntil(busy.retryAt)
      setLeft(seconds)
      if (seconds > 0) return
      clearInterval(id)
      if (busy.auto) retry.current(true)
    }, 250)
    return () => clearInterval(id)
  }, [busy])

  if (!left) return busy.auto ? 'Trying again now.' : 'You can try again now.'
  // Screen readers get the sentence once, not every second.
  return (
    <>
      <span aria-hidden="true">{busy.auto ? 'Trying again in' : 'You can try again in'} <span className="num">{left}</span> {left === 1 ? 'second' : 'seconds'}.</span>
      <span className="visually-hidden">{busy.auto ? 'It tries again by itself in less than a minute.' : 'You can try again in less than a minute.'}</span>
    </>
  )
}
