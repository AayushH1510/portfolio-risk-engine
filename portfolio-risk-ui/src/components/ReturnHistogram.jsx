import { useCallback, useMemo, useRef, useState } from 'react'
import { cssVar } from '../lib/cssVar'
import { niceTicks, stackLabels } from '../lib/canvasLabels'
import useCanvasSize from '../hooks/useCanvasSize'
import { supportsHover } from '../lib/pointer'
import { EMPTY, fmtInt, fmtMoney, fmtPct, isNum } from '../lib/format'
import MetricCard, { MetricRow } from './MetricCard'
import MetricTooltip from './MetricTooltip'
import { ChartEmpty } from './ChartParts'

const N_BINS = 38
const HEIGHT = 230
const FONT = '10px'
const LABEL_ROW = 15
const pct2 = v => fmtPct(v, { digits: 2 })
const signed2 = v => fmtPct(v, { digits: 2, signed: true })

// Every daily return as a histogram (canvas, DESIGN.md Charts). Bars are bone
// at low opacity, bars beyond the VaR cutoff are --loss, and the VaR, CVaR and
// mean markers are labelled along the top, stacked when they would touch.
export default function ReturnHistogram({ portfolioReturns, varPct, cvarPct, varDollar, cvarDollar, confidence }) {
  const canvasRef = useRef(null)
  const geomRef = useRef(null)
  const [tooltip, setTooltip] = useState(null)

  const returns = portfolioReturns ?? []
  const enough = returns.length >= 2
  const stats = useMemo(() => {
    if (!enough) return null
    const mean = returns.reduce((a, b) => a + b, 0) / returns.length
    const std = Math.sqrt(returns.reduce((a, b) => a + (b - mean) ** 2, 0) / returns.length)
    return {
      mean, std,
      minR: Math.min(...returns),
      maxR: Math.max(...returns),
      posPct: returns.filter(r => r > 0).length / returns.length,
    }
  }, [returns, enough])
  const level = fmtPct(confidence, { digits: 0 })

  const draw = useCallback((ctx, W, H) => {
    ctx.clearRect(0, 0, W, H)
    if (!stats) return
    const { mean, std, minR, maxR } = stats
    const num = cssVar('var(--font-num)')
    ctx.font = `${FONT} ${num}`

    // Marker labels first: how many rows they need sets the top padding.
    const markers = [
      isNum(varPct) && { key: 'var', value: varPct, text: `VaR ${pct2(varPct)}`, color: cssVar('var(--loss)'), dash: [5, 4] },
      isNum(cvarPct) && { key: 'cvar', value: cvarPct, text: `CVaR ${pct2(cvarPct)}`, color: cssVar('var(--caution)'), dash: [2, 3] },
      { key: 'mean', value: mean, text: `Mean ${signed2(mean)}`, color: cssVar('var(--text-3)'), dash: [3, 4] },
    ].filter(Boolean)

    const PAD = { right: 8, bottom: 26, left: 34 }
    const PW = W - PAD.left - PAD.right
    const toX = v => PAD.left + ((v - minR) / (maxR - minR || 1)) * PW
    const labels = stackLabels(
      markers.map(m => ({ ...m, x: toX(m.value), width: ctx.measureText(m.text).width })),
      { left: 0, right: W, gap: 10 },
    )
    const rows = Math.max(1, ...labels.map(l => l.row + 1))
    PAD.top = rows * LABEL_ROW + 8
    const PH = H - PAD.top - PAD.bottom

    const binW = (maxR - minR) / N_BINS || 1
    const bins = Array(N_BINS).fill(0)
    returns.forEach(r => { bins[Math.min(Math.floor((r - minR) / binW), N_BINS - 1)]++ })
    const maxCount = Math.max(...bins)
    const yTicks = niceTicks(0, maxCount, 3).filter(v => Number.isInteger(v) && v > 0)
    const top = Math.max(maxCount, ...yTicks)
    const toY = c => PAD.top + (1 - c / top) * PH

    // Gridlines, horizontal only.
    ctx.strokeStyle = cssVar('var(--line-1)')
    ctx.lineWidth = 1
    for (const v of yTicks) {
      const y = Math.round(toY(v)) + 0.5
      ctx.beginPath(); ctx.moveTo(PAD.left, y); ctx.lineTo(PAD.left + PW, y); ctx.stroke()
    }

    // Bars: square corners, a 1px gap between them.
    const bW = PW / N_BINS
    const bone = 'rgb(246 241 234 / 0.22)'
    const loss = cssVar('var(--loss)')
    bins.forEach((count, i) => {
      if (!count) return
      const mid = minR + (i + 0.5) * binW
      ctx.fillStyle = isNum(varPct) && mid < varPct ? loss : bone
      const y = toY(count)
      ctx.fillRect(PAD.left + i * bW + 0.5, y, Math.max(bW - 1, 1), PAD.top + PH - y)
    })

    // Normal curve with the same mean and spread, for comparison.
    if (std > 0) {
      const gauss = x => Math.exp(-0.5 * ((x - mean) / std) ** 2) / (std * Math.sqrt(2 * Math.PI))
      ctx.strokeStyle = 'rgb(246 241 234 / 0.35)'
      ctx.lineWidth = 1
      ctx.beginPath()
      for (let px = 0; px <= PW; px++) {
        const v = minR + (px / PW) * (maxR - minR)
        const y = toY(gauss(v) * returns.length * binW)
        if (px === 0) ctx.moveTo(PAD.left + px, y)
        else ctx.lineTo(PAD.left + px, y)
      }
      ctx.stroke()
    }

    // Zero line.
    if (minR < 0 && maxR > 0) {
      const x = Math.round(toX(0)) + 0.5
      ctx.strokeStyle = 'rgb(246 241 234 / 0.16)'
      ctx.setLineDash([4, 4])
      ctx.beginPath(); ctx.moveTo(x, PAD.top); ctx.lineTo(x, PAD.top + PH); ctx.stroke()
      ctx.setLineDash([])
    }

    // Marker lines, from their label row down through the plot.
    ctx.textBaseline = 'alphabetic'
    ctx.textAlign = 'left'
    for (const l of labels) {
      const x = Math.round(l.x) + 0.5
      const labelY = 4 + l.row * LABEL_ROW + 10
      ctx.strokeStyle = l.color
      ctx.lineWidth = 1.5
      ctx.setLineDash(l.dash)
      ctx.beginPath(); ctx.moveTo(x, labelY + 4); ctx.lineTo(x, PAD.top + PH); ctx.stroke()
      ctx.setLineDash([])
    }
    // Labels last, each on a patch of card colour, so no line runs through one.
    const cardBg = cssVar('var(--surface-2)')
    for (const l of labels) {
      const labelY = 4 + l.row * LABEL_ROW + 10
      ctx.fillStyle = cardBg
      ctx.fillRect(l.start - 3, labelY - 11, l.width + 6, 15)
      ctx.fillStyle = l.color
      ctx.fillText(l.text, l.start, labelY)
    }

    // Axis labels: as many round ticks as fit without touching.
    ctx.fillStyle = cssVar('var(--text-3)')
    const xTicks = niceTicks(minR, maxR, Math.max(2, Math.floor(PW / 64)))
    // One precision for every label, set by the step: 1% steps read −2%, 0.5% steps −1.5%.
    const stepPct = xTicks.length > 1 ? (xTicks[1] - xTicks[0]) * 100 : 1
    const tickDigits = stepPct >= 0.999 ? 0 : stepPct >= 0.099 ? 1 : 2
    let lastEnd = -Infinity
    ctx.textAlign = 'left'
    for (const v of xTicks) {
      const text = fmtPct(v, { digits: tickDigits })
      const w = ctx.measureText(text).width
      const start = Math.min(Math.max(toX(v) - w / 2, PAD.left - 4), W - w)
      if (start < lastEnd + 10) continue
      ctx.fillText(text, start, H - 8)
      lastEnd = start + w
    }
    ctx.textAlign = 'right'
    for (const v of yTicks) ctx.fillText(fmtInt(v), PAD.left - 6, toY(v) + 3.5)

    geomRef.current = {
      W, PAD, PW, PH,
      lines: labels.map(l => ({ key: l.key, x: l.x })),
      bins: bins.map((count, i) => ({ x: PAD.left + i * bW, width: bW, start: minR + i * binW, end: minR + (i + 1) * binW, count })),
    }
  }, [stats, returns, varPct, cvarPct])

  const setCanvasNode = useCanvasSize(canvasRef, draw)

  const pointAt = e => {
    const g = geomRef.current
    const canvas = canvasRef.current
    if (!g || !canvas) return null
    const rect = canvas.getBoundingClientRect()
    return { g, mx: e.clientX - rect.left, my: e.clientY - rect.top }
  }
  const handleMove = e => {
    const p = pointAt(e)
    if (!p) return
    const { g, mx, my } = p
    if (mx < g.PAD.left || mx > g.PAD.left + g.PW || my > g.PAD.top + g.PH) { setTooltip(null); return }
    const line = g.lines.find(l => Math.abs(mx - l.x) < 5)
    if (line) { setTooltip({ kind: line.key, left: line.x, top: my }); return }
    const bin = g.bins.find(b => mx >= b.x && mx < b.x + b.width)
    setTooltip(bin?.count ? { kind: 'bar', left: mx, top: my, bin } : null)
  }
  const handleTap = e => {
    const p = pointAt(e)
    if (!p) return
    const bin = p.g.bins.find(b => p.mx >= b.x && p.mx < b.x + b.width)
    setTooltip(bin?.count ? { kind: 'bar', left: p.mx, top: p.my, bin } : null)
  }

  const tooltipBody = () => {
    switch (tooltip.kind) {
      case 'mean': return <><div className="chart-tooltip-title">Mean daily return</div><div className="num tooltip-value">{signed2(stats.mean)}</div></>
      case 'var': return <><div className="chart-tooltip-title">VaR {level}</div><div className="num tooltip-value" style={{ color: 'var(--loss)' }}>{pct2(varPct)}</div>{isNum(varDollar) && <div className="num">{fmtMoney(varDollar)} per day</div>}</>
      case 'cvar': return <><div className="chart-tooltip-title">CVaR {level}</div><div className="num tooltip-value" style={{ color: 'var(--caution)' }}>{pct2(cvarPct)}</div>{isNum(cvarDollar) && <div className="num">{fmtMoney(cvarDollar)} on average</div>}</>
      case 'bar': return <><div className="chart-tooltip-title num">{pct2(tooltip.bin.start)} to {pct2(tooltip.bin.end)}</div><div className="num tooltip-value">{fmtInt(tooltip.bin.count)} day{tooltip.bin.count === 1 ? '' : 's'}</div></>
      default: return null
    }
  }

  const statCards = [
    { key: 'mean_daily', label: 'Mean daily', value: stats ? signed2(stats.mean) : EMPTY, tone: stats?.mean < 0 ? 'bad' : 'neutral', sub: 'Average day' },
    { key: 'std_dev', label: 'Std dev', value: stats ? pct2(stats.std) : EMPTY, sub: 'Typical daily swing' },
    { key: 'positive_days', label: 'Positive days', value: stats ? fmtPct(stats.posPct, { digits: 0 }) : EMPTY, sub: 'Share of days that gained' },
    { key: 'observations', label: 'Observations', value: fmtInt(returns.length), sub: 'Trading days counted' },
  ]

  return (
    <div className="histogram">
      <div className="legend">
        <span className="legend-item"><span className="marker" style={{ color: 'rgb(246 241 234 / 0.4)' }} />Days</span>
        <span className="legend-item"><span className="marker" style={{ color: 'var(--loss)' }} />Beyond VaR {level}</span>
        <span className="legend-item"><span className="legend-line" data-dash="" style={{ color: 'var(--loss)' }} />VaR</span>
        <span className="legend-item"><span className="legend-line" data-dot="" style={{ color: 'var(--caution)' }} />CVaR</span>
        <span className="legend-item"><span className="legend-line" style={{ color: 'rgb(246 241 234 / 0.35)', borderTopWidth: 1 }} />Normal curve</span>
      </div>

      <div className="histogram-canvas" style={{ height: HEIGHT }}>
        {enough ? (
          <canvas
            ref={setCanvasNode}
            {...(supportsHover ? { onMouseMove: handleMove, onMouseLeave: () => setTooltip(null) } : { onClick: handleTap })}
            aria-label={`Histogram of ${fmtInt(returns.length)} daily returns`}
            role="img"
          />
        ) : (
          <ChartEmpty>Not enough days to draw a distribution</ChartEmpty>
        )}
        {tooltip && (
          <div
            className="popover histogram-tooltip"
            style={{
              left: Math.min(Math.max(tooltip.left - 70, 4), (canvasRef.current?.offsetWidth ?? 999) - 150),
              top: Math.max(tooltip.top - 64, 4),
            }}
          >
            {tooltipBody()}
          </div>
        )}
      </div>

      <MetricRow>
          {statCards.map(s => (
            <MetricCard key={s.key} small label={<MetricTooltip metricKey={s.key}>{s.label}</MetricTooltip>} value={s.value} tone={s.tone} sub={s.sub} />
          ))}
      </MetricRow>
    </div>
  )
}
