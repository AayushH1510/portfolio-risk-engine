import { useCallback, useMemo, useRef, useState } from 'react'
import { cssVar } from '../lib/cssVar'
import { BONE_BAR, binValues, drawHistogram, hitTest } from '../lib/histogramCanvas'
import { stepDigits } from '../lib/canvasLabels'
import useCanvasSize from '../hooks/useCanvasSize'
import { supportsHover } from '../lib/pointer'
import { EMPTY, fmtInt, fmtMoney, fmtPct, isNum } from '../lib/format'
import MetricCard, { MetricRow } from './MetricCard'
import MetricTooltip from './MetricTooltip'
import { ChartEmpty } from './ChartParts'

const N_BINS = 38
const HEIGHT = 230
const FONT = '10px'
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
    if (!stats) { ctx.clearRect(0, 0, W, H); return }
    const { mean, std, minR, maxR } = stats
    const binned = binValues(returns, { lo: minR, hi: maxR, count: N_BINS, anchor: varPct })
    const loss = cssVar('var(--loss)')
    geomRef.current = drawHistogram(ctx, W, H, {
      binned,
      font: `${FONT} ${cssVar('var(--font-num)')}`,
      colors: { line1: cssVar('var(--line-1)'), text3: cssVar('var(--text-3)'), card: cssVar('var(--surface-2)') },
      // Bins are aligned so the VaR cutoff is a bar edge: a bar is either beyond it or not.
      barColor: bin => (isNum(varPct) && bin.end <= varPct + 1e-12 ? loss : BONE_BAR),
      markers: [
        isNum(varPct) && { key: 'var', value: varPct, text: `VaR ${pct2(varPct)}`, color: loss, dash: [5, 4] },
        isNum(cvarPct) && { key: 'cvar', value: cvarPct, text: `CVaR ${pct2(cvarPct)}`, color: cssVar('var(--caution)'), dash: [2, 3] },
        { key: 'mean', value: mean, text: `Mean ${signed2(mean)}`, color: cssVar('var(--text-3)'), dash: [3, 4] },
      ].filter(Boolean),
      refValue: 0,
      // One precision for every label, set by the step: 1% steps read −2%, 0.5% steps −1.5%.
      tickLabel: (v, step) => fmtPct(v, { digits: stepDigits(step) }),
      // Normal curve with the same mean and spread, for comparison.
      overlay: std > 0 ? (c, { toY, PAD, PW, binWidth }) => {
        const gauss = x => Math.exp(-0.5 * ((x - mean) / std) ** 2) / (std * Math.sqrt(2 * Math.PI))
        c.strokeStyle = 'rgb(246 241 234 / 0.35)'
        c.lineWidth = 1
        c.beginPath()
        for (let px = 0; px <= PW; px++) {
          const v = binned.start + (px / PW) * (binned.end - binned.start)
          const y = toY(gauss(v) * returns.length * binWidth)
          if (px === 0) c.moveTo(PAD.left + px, y)
          else c.lineTo(PAD.left + px, y)
        }
        c.stroke()
      } : undefined,
    })
  }, [stats, returns, varPct, cvarPct])

  const setCanvasNode = useCanvasSize(canvasRef, draw)

  const pointAt = e => {
    const canvas = canvasRef.current
    if (!geomRef.current || !canvas) return null
    const rect = canvas.getBoundingClientRect()
    return [e.clientX - rect.left, e.clientY - rect.top]
  }
  const handleMove = e => { const p = pointAt(e); if (p) setTooltip(hitTest(geomRef.current, ...p)) }
  const handleTap = e => { const p = pointAt(e); if (p) setTooltip(hitTest(geomRef.current, ...p, { lines: false })) }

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
