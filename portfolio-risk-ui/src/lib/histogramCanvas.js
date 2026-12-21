// Shared drawing for the raw-canvas histograms (daily returns on Risk
// Analysis, final values on Monte Carlo). DESIGN.md, Charts: bone bars at low
// opacity, loss bars in --loss, labelled marker lines that never collide.
import { niceTicks, stackLabels } from './canvasLabels.js'

export const BONE_BAR = 'rgb(246 241 234 / 0.22)'
const LABEL_ROW = 15

// Puts `values` into bins of equal width across about [lo, hi]. The bins are
// shifted so `anchor` (a cutoff such as VaR or the starting value) falls on a
// bin edge, which keeps every bar entirely on one side of it. Values outside
// the range go into the end bins, which are then flagged open-ended.
export function binValues(values, { lo, hi, count, anchor }) {
  const width = (hi - lo) / count || 1
  let start = lo
  if (Number.isFinite(anchor) && anchor > lo && anchor < hi) {
    start = anchor - Math.ceil((anchor - lo) / width - 1e-9) * width
  }
  const n = Math.max(1, Math.ceil((hi - start) / width - 1e-9))
  const bins = Array.from({ length: n }, (_, i) => ({ start: start + i * width, end: start + (i + 1) * width, count: 0 }))
  let under = 0
  let over = 0
  for (const v of values) {
    const i = Math.floor((v - start) / width)
    if (i < 0) under++
    if (i >= n && v > start + n * width) over++
    bins[Math.min(n - 1, Math.max(0, i))].count++
  }
  bins[0].openStart = under > 0
  bins[n - 1].openEnd = over > 0
  return { bins, start, end: start + n * width, width }
}

// The value at rank q (0..1) of an already sorted array.
export const quantile = (sorted, q) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(q * sorted.length)))]

// Draws the histogram and returns its geometry for hit-testing.
//   binned     result of binValues
//   barColor   bin => colour
//   markers    [{ key, value, text, color, dash }] drawn as labelled lines
//   refValue   optional unlabelled zero-style line
//   tickLabel  (value, step) => axis text
//   overlay    optional (ctx, scale) => void, drawn over the bars
//   colors     { line1, text3, card } resolved CSS colours
export function drawHistogram(ctx, W, H, { binned, barColor, markers = [], refValue, tickLabel, overlay, font, colors }) {
  ctx.clearRect(0, 0, W, H)
  ctx.font = font
  const { bins, start: lo, end: hi } = binned

  const PAD = { right: 8, bottom: 26, left: 34 }
  const PW = W - PAD.left - PAD.right
  const toX = v => PAD.left + ((v - lo) / (hi - lo || 1)) * PW
  const labels = stackLabels(
    markers.map(m => ({ ...m, x: Math.min(Math.max(toX(m.value), PAD.left), PAD.left + PW), width: ctx.measureText(m.text).width })),
    { left: 0, right: W, gap: 10 },
  )
  const rows = Math.max(1, ...labels.map(l => l.row + 1))
  PAD.top = rows * LABEL_ROW + 8
  const PH = H - PAD.top - PAD.bottom

  const maxCount = Math.max(1, ...bins.map(b => b.count))
  const yTicks = niceTicks(0, maxCount, 3).filter(v => Number.isInteger(v) && v > 0)
  const top = Math.max(maxCount, ...yTicks)
  const toY = c => PAD.top + (1 - c / top) * PH

  // Gridlines, horizontal only.
  ctx.strokeStyle = colors.line1
  ctx.lineWidth = 1
  for (const v of yTicks) {
    const y = Math.round(toY(v)) + 0.5
    ctx.beginPath(); ctx.moveTo(PAD.left, y); ctx.lineTo(PAD.left + PW, y); ctx.stroke()
  }

  // Bars: square corners, a 1px gap between them.
  const geomBins = bins.map(b => {
    const x = toX(b.start)
    const w = toX(b.end) - x
    if (b.count) {
      ctx.fillStyle = barColor(b)
      const y = toY(b.count)
      ctx.fillRect(x + 0.5, y, Math.max(w - 1, 1), PAD.top + PH - y)
    }
    return { ...b, x, width: w }
  })

  overlay?.(ctx, { toX, toY, PAD, PW, PH, binWidth: binned.width })

  if (Number.isFinite(refValue) && refValue > lo && refValue < hi) {
    const x = Math.round(toX(refValue)) + 0.5
    ctx.strokeStyle = 'rgb(246 241 234 / 0.16)'
    ctx.setLineDash([4, 4])
    ctx.beginPath(); ctx.moveTo(x, PAD.top); ctx.lineTo(x, PAD.top + PH); ctx.stroke()
    ctx.setLineDash([])
  }

  // Marker lines from their label row down, then the labels on a patch of
  // card colour so no line runs through one.
  ctx.textBaseline = 'alphabetic'
  ctx.textAlign = 'left'
  const labelY = l => 4 + l.row * LABEL_ROW + 10
  for (const l of labels) {
    const x = Math.round(l.x) + 0.5
    ctx.strokeStyle = l.color
    ctx.lineWidth = 1.5
    ctx.setLineDash(l.dash ?? [])
    ctx.beginPath(); ctx.moveTo(x, labelY(l) + 4); ctx.lineTo(x, PAD.top + PH); ctx.stroke()
    ctx.setLineDash([])
  }
  for (const l of labels) {
    ctx.fillStyle = colors.card
    ctx.fillRect(l.start - 3, labelY(l) - 11, l.width + 6, 15)
    ctx.fillStyle = l.color
    ctx.fillText(l.text, l.start, labelY(l))
  }

  // Axis labels: as many round ticks as fit without touching.
  ctx.fillStyle = colors.text3
  const xTicks = niceTicks(lo, hi, Math.max(2, Math.floor(PW / 64)))
  const step = xTicks.length > 1 ? xTicks[1] - xTicks[0] : hi - lo
  let lastEnd = -Infinity
  for (const v of xTicks) {
    const text = tickLabel(v, step)
    const w = ctx.measureText(text).width
    const start = Math.min(Math.max(toX(v) - w / 2, PAD.left - 4), W - w)
    if (start < lastEnd + 10) continue
    ctx.fillText(text, start, H - 8)
    lastEnd = start + w
  }
  ctx.textAlign = 'right'
  for (const v of yTicks) ctx.fillText(String(v), PAD.left - 6, toY(v) + 3.5)

  return { W, PAD, PW, PH, lines: labels.map(l => ({ key: l.key, x: l.x })), bins: geomBins }
}

// Shared pointer handling: which marker line or bar is under the pointer.
export function hitTest(geom, mx, my, { lines = true } = {}) {
  if (!geom) return null
  const { PAD, PW, PH } = geom
  if (mx < PAD.left || mx > PAD.left + PW || my > PAD.top + PH) return null
  const line = lines && geom.lines.find(l => Math.abs(mx - l.x) < 5)
  if (line) return { kind: line.key, left: line.x, top: my }
  const bin = geom.bins.find(b => mx >= b.x && mx < b.x + b.width)
  return bin?.count ? { kind: 'bar', left: mx, top: my, bin } : null
}
