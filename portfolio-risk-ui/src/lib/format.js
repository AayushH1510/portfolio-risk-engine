// The only place the app turns a number into text (DESIGN.md, "Layout for real
// data"). Every formatter takes the raw value, uses a true minus sign (U+2212),
// and returns EMPTY for null, undefined, NaN and Infinity.

export const EMPTY = '—'
const MINUS = '\u2212'

export const isNum = v => typeof v === 'number' && Number.isFinite(v)

// Sign is decided after rounding, so −0.0004 at one decimal reads "0.0", never
// "−0.0". `signed` adds a plus to positive values.
function withSign(v, text, signed, prefix = '') {
  if (!/[1-9]/.test(text)) return prefix + text
  if (v < 0) return MINUS + prefix + text
  return (signed ? '+' : '') + prefix + text
}

const group = (abs, digits) => abs.toLocaleString('en-US', {
  minimumFractionDigits: digits, maximumFractionDigits: digits,
})

// 0.1623 → "16.2%". Values are fractions, as the API returns them.
export function fmtPct(v, { digits = 1, signed = false } = {}) {
  if (!isNum(v)) return EMPTY
  return withSign(v, `${group(Math.abs(v) * 100, digits)}%`, signed)
}

// Ratios and other plain decimals: Sharpe, beta, correlation.
export function fmtRatio(v, { digits = 2, signed = false } = {}) {
  if (!isNum(v)) return EMPTY
  return withSign(v, group(Math.abs(v), digits), signed)
}

// Valuation multiples: 8.2 → "8.2x".
export function fmtMultiple(v, { digits = 1 } = {}) {
  if (!isNum(v)) return EMPTY
  return withSign(v, `${group(Math.abs(v), digits)}x`)
}

export const fmtInt = v => fmtRatio(v, { digits: 0 })

// 81 → "81/100".
export const fmtScore = v => (isNum(v) ? `${Math.round(v)}/100` : EMPTY)

const COMPACT_UNITS = [[1e12, 'T'], [1e9, 'B'], [1e6, 'M'], [1e3, 'K'], [1, '']]

// Three significant figures: 1284330 → "1.28M", 10000000 → "10M".
function compactText(abs) {
  for (let i = 0; i < COMPACT_UNITS.length; i++) {
    const [size, unit] = COMPACT_UNITS[i]
    if (abs < size && size !== 1) continue
    const n = abs / size
    const digits = n >= 100 ? 0 : n >= 10 ? 1 : 2
    const rounded = Number(n.toFixed(digits))
    // 999,950 rounds up into the next unit: "$1M", not "$1000K".
    if (rounded >= 1000 && i > 0) return compactText(COMPACT_UNITS[i - 1][0])
    return `${rounded}${unit}`
  }
}

// "USD" → "$", "TWD" → "NT$", "DKK" → "DKK ". A currency that is null or not a
// code gives no symbol: better a bare number than the wrong currency.
function currencyPrefix(currency) {
  if (currency === 'USD') return '$'
  if (!/^[A-Z]{3}$/.test(currency ?? '')) return ''
  const symbol = new Intl.NumberFormat('en-US', { style: 'currency', currency })
    .formatToParts(0).find(p => p.type === 'currency').value
  return symbol === currency ? `${currency}\u00a0` : symbol
}

// Every digit: "−$1,284,330". For tooltips, titles and tables with room.
export function fmtMoneyFull(v, { digits = 0, signed = false, currency = 'USD' } = {}) {
  if (!isNum(v)) return EMPTY
  return withSign(v, group(Math.abs(v), digits), signed, currencyPrefix(currency))
}

export function fmtMoneyCompact(v, { signed = false, currency = 'USD' } = {}) {
  if (!isNum(v)) return EMPTY
  return withSign(v, compactText(Math.abs(v)), signed, currencyPrefix(currency))
}

// The default for dollars: written out up to 7 characters including the sign,
// compact beyond that. Pair it with fmtMoneyFull in a title.
export function fmtMoney(v, { signed = false } = {}) {
  const full = fmtMoneyFull(v, { signed })
  return full.length > 7 ? fmtMoneyCompact(v, { signed }) : full
}

// Share prices keep their cents: "$480.12".
export const fmtPrice = (v, { currency } = {}) => fmtMoneyFull(v, { digits: 2, currency })

// Large counts without a currency, such as share volume: "52.3M".
export const fmtCount = v => (isNum(v) ? withSign(v, compactText(Math.abs(v)), false) : EMPTY)

function dateText(iso, options) {
  const d = new Date(iso)
  if (!iso || Number.isNaN(d.getTime())) return ''
  // A date without a time is parsed as UTC midnight, so it has to be read back
  // as UTC too or it lands on the day before in the Americas.
  const timeZone = /^\d{4}-\d{2}-\d{2}$/.test(iso) ? 'UTC' : undefined
  return d.toLocaleDateString('en-GB', { ...options, timeZone })
}
// "5 Oct 2026", and the shorter forms for chart axes: "5 Oct", "Oct 26".
export const fmtDate  = iso => dateText(iso, { day: 'numeric', month: 'short', year: 'numeric' })
export const fmtDay   = iso => dateText(iso, { day: 'numeric', month: 'short' })
export const fmtMonth = iso => dateText(iso, { month: 'short', year: '2-digit' })

// "04:00", in the reader's own time zone.
export const fmtTime = time => new Date(time).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })

// Splits a formatted value from its unit so the unit can be set dimmer:
// "81/100" → ["81", "/100"], "−16.2%" → ["−16.2", "%"].
export function splitUnit(text) {
  const m = /^(.*\d)(%|\/100)$/.exec(text)
  return m ? [m[1], m[2]] : [text, '']
}

// For CSV files: ASCII minus so spreadsheets read the cell as a number, and
// "N/A" in place of the dash.
export const toPlain = text => (text === EMPTY ? 'N/A' : text.replaceAll(MINUS, '-'))
