import { useCallback, useRef, useState } from 'react'
import { cssVar } from '../lib/cssVar'
import MetricTooltip from './MetricTooltip'
import useCanvasSize from '../hooks/useCanvasSize'
import { supportsHover } from '../lib/pointer'
import { fmtInt, fmtMoney, fmtPct } from '../lib/format'

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v))

export default function ReturnHistogram({ portfolioReturns, varPct, cvarPct, varDollar, cvarDollar, confidence }) {
  const canvasRef = useRef(null)
  const geomRef   = useRef(null)
  const [tooltip, setTooltip] = useState(null)

  if (!portfolioReturns?.length) return null

  const returns = portfolioReturns
  const mean    = returns.reduce((a, b) => a + b, 0) / returns.length
  const std     = Math.sqrt(returns.reduce((a, b) => a + (b - mean) ** 2, 0) / returns.length)
  const minR    = Math.min(...returns)
  const maxR    = Math.max(...returns)
  const posPct  = returns.filter(r => r > 0).length / returns.length
  const fmt     = v => fmtPct(v, { digits: 2 })
  const level   = fmtPct(confidence, { digits: 0 })

  // Annualised so it's on the same scale as the Volatility metric card's own
  // < 0.20 / < 0.35 "good/warning/bad" cutoffs (Dashboard.jsx) — reusing that
  // established threshold here rather than inventing a new one for what's
  // fundamentally the same underlying spread, just daily instead of annual.
  const annualisedStd = std * Math.sqrt(252)
  const tightSpread    = annualisedStd < 0.20

  const draw = useCallback((ctx, W, H) => {
    // Horizontal padding scales with the canvas's own width, the same
    // proportional approach RiskGauge's R-relative drawing math uses
    // (RESPONSIVE_AUDIT §5 flagged this as the one canvas component still on
    // fixed px padding). Vertical padding stays a fixed constant on purpose:
    // this canvas's CSS height is a literal 200px at every viewport (see the
    // <canvas> style below), so there's no vertical size to scale against —
    // only width actually varies with the container. The clamp ceilings
    // equal the original fixed values (36/16); any container wider than
    // ~420px (the point at which W*0.085 and W*0.03 both hit their ceiling)
    // still resolves to exactly those, which is every desktop width this
    // renders at. The floors keep enough room for the axis-label text once
    // the card narrows to phone width.
    const PAD = {
      top: 16,
      right: clamp(W * 0.03, 10, 16),
      bottom: 36,
      left: clamp(W * 0.085, 24, 36),
    }
    const PW  = W - PAD.left - PAD.right
    const PH  = H - PAD.top  - PAD.bottom

    const N_BINS = 38
    const binW   = (maxR - minR) / N_BINS
    const bins   = Array(N_BINS).fill(0)
    returns.forEach(r => {
      const idx = Math.min(Math.floor((r - minR) / binW), N_BINS - 1)
      bins[idx]++
    })
    const maxCount = Math.max(...bins)

    const toX = v => PAD.left + ((v - minR) / (maxR - minR)) * PW
    const toY = v => PAD.top  + (1 - v / maxCount) * PH

    // Clean dark background
    ctx.fillStyle = cssVar('var(--surface-card)')
    ctx.fillRect(0, 0, W, H)

    // Subtle grid lines — DESIGN.md Charts spec: --line-faint, 1px, solid
    ctx.strokeStyle = cssVar('var(--line-faint)')
    ctx.lineWidth   = 1
    for (let i = 1; i <= 4; i++) {
      const y = PAD.top + (i / 4) * PH
      ctx.beginPath()
      ctx.moveTo(PAD.left, y)
      ctx.lineTo(PAD.left + PW, y)
      ctx.stroke()
    }

    // Zero line
    const zeroX = toX(0)
    ctx.strokeStyle = cssVar('rgba(var(--text-primary-rgb),0.12)')
    ctx.lineWidth   = 1
    ctx.setLineDash([3, 4])
    ctx.beginPath(); ctx.moveTo(zeroX, PAD.top); ctx.lineTo(zeroX, PAD.top + PH); ctx.stroke()
    ctx.setLineDash([])

    // Tail shading (left of VaR)
    const varX = toX(varPct)
    ctx.fillStyle = cssVar('rgba(var(--signal-negative-rgb),0.05)')
    ctx.fillRect(PAD.left, PAD.top, varX - PAD.left, PH)

    // VaR line
    ctx.strokeStyle = cssVar('rgba(var(--signal-negative-rgb),0.6)')
    ctx.lineWidth   = 1.5
    ctx.setLineDash([5, 4])
    ctx.beginPath(); ctx.moveTo(varX, PAD.top); ctx.lineTo(varX, PAD.top + PH); ctx.stroke()
    ctx.setLineDash([])

    // CVaR line
    const cvarX = toX(cvarPct)
    ctx.strokeStyle = cssVar('rgba(var(--signal-caution-rgb),0.55)')
    ctx.lineWidth   = 1.5
    ctx.setLineDash([5, 4])
    ctx.beginPath(); ctx.moveTo(cvarX, PAD.top); ctx.lineTo(cvarX, PAD.top + PH); ctx.stroke()
    ctx.setLineDash([])

    // Bars
    const bW = PW / N_BINS
    bins.forEach((count, i) => {
      if (count === 0) return
      const binMid = minR + (i + 0.5) * binW
      const x      = PAD.left + (i / N_BINS) * PW
      const barH   = (count / maxCount) * PH
      const y      = PAD.top + PH - barH

      const rgb = binMid < varPct
        ? cssVar('var(--signal-negative-rgb)')
        : binMid < 0
          ? cssVar('var(--signal-caution-rgb)')
          : cssVar('var(--text-primary-rgb)')
      const alpha = binMid < varPct ? 0.7 : binMid < 0 ? 0.55 : 0.4

      // Bar body — square corners, no rounding (DESIGN.md: zero radius, no exceptions)
      ctx.fillStyle = `rgba(${rgb},${alpha})`
      ctx.fillRect(x + 1, y, bW - 2, barH)

      // Top cap
      ctx.fillStyle = `rgba(${rgb},1)`
      ctx.fillRect(x + 1, y, bW - 2, 1.5)
    })

    // Normal distribution curve
    const gaussian = x => {
      return Math.exp(-0.5 * ((x - mean) / std) ** 2) / (std * Math.sqrt(2 * Math.PI))
    }
    const scaleFactor = maxCount / (gaussian(mean) * returns.length * binW)

    ctx.beginPath()
    ctx.strokeStyle = cssVar('rgba(var(--text-primary-rgb),0.18)')
    ctx.lineWidth   = 1.5
    for (let i = 0; i <= PW; i++) {
      const rv = minR + (i / PW) * (maxR - minR)
      const gv = gaussian(rv) * returns.length * binW * scaleFactor
      const x  = PAD.left + i
      const y  = PAD.top + PH - (gv / maxCount) * PH
      if (i === 0) ctx.moveTo(x, y)
      else         ctx.lineTo(x, y)
    }
    ctx.stroke()

    // X-axis labels
    ctx.fillStyle = cssVar('var(--text-3)')
    ctx.font      = `10px ${cssVar('var(--font-mono)')}`
    ctx.textAlign = 'center'
    const xTicks  = W < 480 ? 4 : 6
    for (let i = 0; i <= xTicks; i++) {
      const v = minR + (i / xTicks) * (maxR - minR)
      if (i === xTicks) ctx.textAlign = 'right'
      ctx.fillText(fmtPct(v), i === xTicks ? W - 4 : PAD.left + (i / xTicks) * PW, H - 8)
    }

    // Y-axis labels
    ctx.textAlign = 'right'
    ctx.fillStyle = cssVar('var(--text-3)')
    const yTicks  = 3
    for (let i = 1; i <= yTicks; i++) {
      const v = Math.round((i / yTicks) * maxCount)
      ctx.fillText(v, PAD.left - 6, PAD.top + (1 - i / yTicks) * PH + 4)
    }

    // Labels on lines
    const meanX = toX(mean)
    ctx.font      = `10px ${cssVar('var(--font-mono)')}`
    ctx.textAlign = 'center'
    ctx.fillStyle = cssVar('rgba(var(--signal-negative-rgb),0.85)')
    ctx.fillText(`VaR ${level}`, varX, PAD.top + 10)

    ctx.fillStyle = cssVar('rgba(var(--signal-caution-rgb),0.85)')
    ctx.fillText('CVaR', cvarX, PAD.top + (varX - cvarX < 50 ? 24 : 10)) // one line lower when the two labels would touch

    ctx.fillStyle = cssVar('var(--text-3)')
    ctx.fillText('Mean', meanX, PAD.top + 10)

    // Hit-test geometry for hover — recomputed every draw so mouse moves
    // always test against the coordinates actually on screen right now,
    // not a stale layout from a previous render (matches the pattern in
    // Frontier.jsx's canvas hover, the only other raw-canvas chart with
    // interactive hover in this app).
    geomRef.current = {
      W, H, PAD, PW, PH,
      meanX, varX, cvarX,
      bins: bins.map((count, i) => ({
        x: PAD.left + (i / N_BINS) * PW,
        width: bW,
        binStart: minR + i * binW,
        binEnd: minR + (i + 1) * binW,
        count,
      })),
    }

  }, [portfolioReturns, varPct, cvarPct, confidence])

  const setCanvasNode = useCanvasSize(canvasRef, draw)

  const handleMouseMove = e => {
    const canvas = canvasRef.current
    const g = geomRef.current
    if (!canvas || !g) return
    const rect = canvas.getBoundingClientRect()
    const mx = e.clientX - rect.left
    const my = e.clientY - rect.top

    // Bottom strip — x-axis tick labels live here (H - PAD.bottom to H).
    if (my >= g.PAD.top + g.PH && mx >= g.PAD.left && mx <= g.W - g.PAD.right) {
      setTooltip({ kind: 'xaxis', left: mx, top: g.PAD.top + g.PH })
      return
    }
    // Left strip — y-axis tick labels live here (0 to PAD.left).
    if (mx <= g.PAD.left && my >= g.PAD.top && my <= g.PAD.top + g.PH) {
      setTooltip({ kind: 'yaxis', left: g.PAD.left, top: my })
      return
    }
    // Outside the plot area and both axis strips (top/right margins, or off
    // the bottom-left corner) — nothing meaningful to show.
    if (mx < g.PAD.left || mx > g.W - g.PAD.right || my < g.PAD.top || my > g.PAD.top + g.PH) {
      setTooltip(null)
      return
    }

    // Inside the main plot — lines get first claim within a tight pixel
    // tolerance (they're precise 1.5px targets), bars are the fallback,
    // covering the rest of the plot as one continuous hoverable surface.
    const LINE_TOL = 5
    if (Math.abs(mx - g.varX) < LINE_TOL) { setTooltip({ kind: 'var', left: g.varX, top: my }); return }
    if (Math.abs(mx - g.cvarX) < LINE_TOL) { setTooltip({ kind: 'cvar', left: g.cvarX, top: my }); return }
    if (Math.abs(mx - g.meanX) < LINE_TOL) { setTooltip({ kind: 'mean', left: g.meanX, top: my }); return }

    const bin = g.bins.find(b => mx >= b.x && mx < b.x + b.width)
    setTooltip(bin ? { kind: 'bar', left: mx, top: my, bin } : null)
  }

  // Touch path — bound instead of handleMouseMove/handleMouseLeave when
  // supportsHover is false (see the canvas element below). The histogram's
  // bins are discrete and already wide enough to be a clean tap target on
  // their own, so this skips the axis-strip/line-tolerance cascade above
  // entirely and just answers "which bin, if any, was tapped" — tapping
  // between bins (or in the margin) clears the tooltip the same way a miss
  // does for the mouse path.
  const handleBinTap = e => {
    const canvas = canvasRef.current
    const g = geomRef.current
    if (!canvas || !g) return
    const rect = canvas.getBoundingClientRect()
    const mx = e.clientX - rect.left
    const my = e.clientY - rect.top
    const bin = g.bins.find(b => mx >= b.x && mx < b.x + b.width)
    setTooltip(bin ? { kind: 'bar', left: mx, top: my, bin } : null)
  }

  const TOOLTIP_LABEL = { fontSize: 10, fontWeight: 500, letterSpacing: '0.05em', textTransform: 'uppercase', fontFamily: 'var(--font-primary)', color: 'var(--text-muted)', marginBottom: 3 }
  const TOOLTIP_VALUE = { fontSize: 12, fontWeight: 700, fontFamily: 'var(--font-mono)', color: 'var(--text-primary)' }

  const renderTooltipContent = () => {
    switch (tooltip.kind) {
      case 'mean':
        return (<>
          <div style={{ ...TOOLTIP_LABEL, color: 'rgba(var(--text-primary-rgb),0.5)' }}>Mean daily return</div>
          <div style={TOOLTIP_VALUE}>{fmt(mean)}</div>
        </>)
      case 'var':
        return (<>
          <div style={{ ...TOOLTIP_LABEL, color: 'var(--signal-negative)' }}>VaR {level}</div>
          <div style={{ ...TOOLTIP_VALUE, color: 'var(--signal-negative)' }}>{fmt(varPct)}</div>
          {varDollar != null && <div style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 2 }}>{fmtMoney(Math.abs(varDollar))} per day</div>}
        </>)
      case 'cvar':
        return (<>
          <div style={{ ...TOOLTIP_LABEL, color: 'var(--signal-caution)' }}>CVaR {level}</div>
          <div style={{ ...TOOLTIP_VALUE, color: 'var(--signal-caution)' }}>{fmt(cvarPct)}</div>
          {cvarDollar != null && <div style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 2 }}>{fmtMoney(Math.abs(cvarDollar))} avg</div>}
        </>)
      case 'bar':
        return (<>
          <div style={TOOLTIP_LABEL}>{fmt(tooltip.bin.binStart)} to {fmt(tooltip.bin.binEnd)}</div>
          <div style={TOOLTIP_VALUE}>{tooltip.bin.count} day{tooltip.bin.count === 1 ? '' : 's'}</div>
        </>)
      case 'xaxis':
        return <div style={{ fontSize: 10, color: 'var(--text-secondary)', maxWidth: 140 }}>The size of a day's gain or loss</div>
      case 'yaxis':
        return <div style={{ fontSize: 10, color: 'var(--text-secondary)', maxWidth: 140 }}>How many days fell in that range</div>
      default:
        return null
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>

      {/* Legend */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px 16px', fontSize: 11, color: 'var(--text-muted)' }}>
        {[
          { color: 'rgba(var(--text-primary-rgb),0.45)',  label: 'Gain days' },
          { color: 'rgba(var(--signal-caution-rgb),0.6)', label: 'Small loss' },
          { color: 'rgba(var(--signal-negative-rgb),0.75)',  label: 'Tail risk' },
          { color: null,                    label: 'VaR / CVaR', dashed: true },
          { color: 'rgba(var(--text-primary-rgb),0.2)', label: 'Normal curve', line: true },
        ].map(l => (
          <span key={l.label} style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
            {l.dashed ? (
              <div style={{ width: 16, height: 0, borderBottom: '1.5px dashed rgba(var(--signal-negative-rgb),0.7)' }}/>
            ) : l.line ? (
              <div style={{ width: 16, height: 0, borderBottom: `1.5px solid ${l.color}` }}/>
            ) : (
              <div style={{ width: 8, height: 8, background: l.color }}/>
            )}
            {l.label}
          </span>
        ))}
      </div>

      {/* Canvas */}
      <div style={{
        position: 'relative',
        overflow: 'hidden',
        border: 'var(--border-faint)', borderRadius: 12,
      }}>
        <canvas
          ref={setCanvasNode}
          {...(supportsHover
            ? { onMouseMove: handleMouseMove, onMouseLeave: () => setTooltip(null) }
            : { onClick: handleBinTap })}
          style={{ width: '100%', height: 200, display: 'block', cursor: supportsHover && tooltip ? 'crosshair' : 'default' }}
        />
        {tooltip && (
          <div style={{
            position: 'absolute',
            left: Math.min(Math.max(tooltip.left - 60, 4), (canvasRef.current?.offsetWidth || 999) - 140),
            top: Math.max(tooltip.top - 54, 4),
            background: 'var(--surface-elevated)',
            border: 'var(--border-emphasis)', borderRadius: 10,
            padding: '8px 10px',
            pointerEvents: 'none',
            zIndex: 10,
            minWidth: 120,
          }}>
            {renderTooltipContent()}
          </div>
        )}
      </div>

      {/* Stats row — flex-wrap, not grid repeat(4,1fr): the outstanding
          RESPONSIVE_AUDIT.md item this fixes ("OBSERVATIONS" truncating at
          320px). Same reasoning and fix as Dashboard's metric-card rows and
          MonteCarlo's own metrics row (index.css) — grid shares one column
          count across every wrapped row, stranding a non-dividing remainder
          at a narrow shared width; flex sizes each wrapped line
          independently. */}
      <div className="return-histogram-stats-row" style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
        {[
          { key: 'mean_daily',    label: 'Mean daily',    value: fmtPct(mean),  color: mean >= 0 ? 'var(--signal-positive)' : 'var(--signal-negative)' },
          { key: 'std_dev',       label: 'Std dev',       value: fmtPct(std),   color: 'var(--text-primary)' },
          { key: 'positive_days', label: 'Positive days', value: fmtPct(posPct), color: posPct > 0.5 ? 'var(--signal-positive)' : 'var(--signal-negative)' },
          { key: 'observations',  label: 'Observations',  value: fmtInt(returns.length), color: 'var(--text-muted)' },
        ].map(s => (
          <div key={s.label} style={{
            padding: '8px 12px',
            background: 'var(--surface-elevated)',
            border: 'var(--border-faint)', borderRadius: 12,
          }}>
            <div style={{ fontSize: 'var(--text-caption)', color: 'var(--text-muted)', marginBottom: 4, textTransform: 'uppercase', letterSpacing: 'var(--tracking-caption)', fontWeight: 'var(--weight-medium)', fontFamily: 'var(--font-label)' }}>
              <MetricTooltip metricKey={s.key}>{s.label}</MetricTooltip>
            </div>
            <div style={{ fontSize: 13, fontWeight: 700, fontFamily: 'var(--font-mono)', color: s.color }}>
              {s.value}
            </div>
          </div>
        ))}
      </div>

      <div style={{ fontSize: 10, color: 'var(--text-muted)', lineHeight: 1.5 }}>
        {tightSpread
          ? 'Most days cluster tightly around the average, a sign of predictable performance.'
          : 'Returns are spread widely, including some sharp outlier days.'}
      </div>
    </div>
  )
}
