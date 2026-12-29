// The answers shown as a busy notice (components/BusyNotice.jsx) instead of an error
// message. Prices come with `limit` in the body (api.py, _busy_response): "minute", "day",
// or "provider" when the data provider itself didn't answer. Finnhub's own limit
// (stock_detail_route.py) is known by its message, and 429 is the app's limit per visitor.
// Every other error keeps the message the backend sent.
//
// Returns null, or { kind, retryAt, auto }. `auto`: the notice tries again by itself when
// the countdown ends. Only once: pass `wasAuto` when the request that failed was that try.
export function busyInfo(status, body, wasAuto = false) {
  if (status === 429) return { kind: 'visitor' }
  if (status !== 503) return null
  const retryAt = body?.retry_after > 0 ? Date.now() + body.retry_after * 1000 : null
  if (body?.limit === 'minute' && retryAt) return { kind: 'minute', retryAt, auto: !wasAuto }
  if (body?.limit === 'day') return { kind: 'day', retryAt }
  if (body?.limit === 'provider') return { kind: 'provider' }
  return typeof body?.detail === 'string' && /rate limit/i.test(body.detail) ? { kind: 'data' } : null
}

export const busyFromError = (err, wasAuto) => busyInfo(err.response?.status, err.response?.data, wasAuto)

export const secondsUntil = (time, now = Date.now()) => Math.max(0, Math.ceil((time - now) / 1000))
