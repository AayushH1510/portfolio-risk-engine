import { useCallback, useMemo, useRef, useState } from 'react'
import { cssVar } from '../lib/cssVar'
import { BONE_BAR, binValues, drawHistogram, hitTest, quantile } from '../lib/histogramCanvas'
import useCanvasSize from '../hooks/useCanvasSize'
import { supportsHover } from '../lib/pointer'
import { fmtInt, fmtMoney, fmtPct, isNum } from '../lib/format'
import { ChartEmpty } from './ChartParts'

const N_BINS = 32
const HEIGHT = 230
const FONT = '10px'

// Where every simulated year ends (canvas, DESIGN.md Charts). Bars that end
// below the starting value are --loss; the starting value and the median are
// labelled lines along the top, stacked when they would touch. The range is
// the 1st to 99th percentile so one extreme path cannot flatten the rest; the
// end bars collect anything beyond it and say so in their tooltip.
// `pending` replaces the canvas with a state message at the same size.
export default function FinalValueHistogram({ finals, start, median, pending }) {
  const canvasRef = useRef(null)
  const geomRef = useRef(null)
  const [tooltip, setTooltip] = useState(null)

  const values = finals ?? []
  const enough = values.length >= 2 && isNum(start)
  const range = useMemo(() => {
    if (!enough) return null
    const sorted = [...values].sort((a, b) => a - b)
    const lo = Math.min(quantile(sorted, 0.01), start, isNum(median) ? median : start)
    const hi = Math.max(quantile(sorted, 0.99), start, isNum(median) ? median : start)
    return hi > lo ? { lo, hi } : { lo: lo * 0.95 || -1, hi: hi * 1.05 || 1 }
  }, [values, enough, start, median])

  const draw = useCallback((ctx, W, H) => {
    if (!range) { ctx.clearRect(0, 0, W, H); return }
    const binned = binValues(values, { ...range, count: N_BINS, anchor: start })
    const loss = cssVar('var(--loss)')
    geomRef.current = drawHistogram(ctx, W, H, {
      binned,
      font: `${FONT} ${cssVar('var(--font-num)')}`,
      colors: { line1: cssVar('var(--line-1)'), text3: cssVar('var(--text-3)'), card: cssVar('var(--surface-2)') },
      // Bins are aligned so the starting value is a bar edge.
      barColor: bin => (bin.end <= start + 1e-9 ? loss : BONE_BAR),
      markers: [
        { key: 'start', value: start, text: `Start ${fmtMoney(start)}`, color: cssVar('var(--text-3)'), dash: [4, 4] },
        isNum(median) && { key: 'median', value: median, text: `Median ${fmtMoney(median)}`, color: cssVar('var(--text-1)'), dash: [] },
      ].filter(Boolean),
      tickLabel: v => fmtMoney(v),
    })
  }, [values, range, start, median])

  const setCanvasNode = useCanvasSize(canvasRef, draw)

  const pointAt = e => {
    const canvas = canvasRef.current
    if (!geomRef.current || !canvas) return null
    const rect = canvas.getBoundingClientRect()
    return [e.clientX - rect.left, e.clientY - rect.top]
  }
  const handleMove = e => { const p = pointAt(e); if (p) setTooltip(hitTest(geomRef.current, ...p)) }
  const handleTap = e => { const p = pointAt(e); if (p) setTooltip(hitTest(geomRef.current, ...p, { lines: false })) }

  const binTitle = bin => (bin.openStart ? `Up to ${fmtMoney(bin.end)}`
    : bin.openEnd ? `${fmtMoney(bin.start)} or more`
      : `${fmtMoney(bin.start)} to ${fmtMoney(bin.end)}`)

  const tooltipBody = () => {
    switch (tooltip.kind) {
      case 'start': return <><div className="chart-tooltip-title">Starting value</div><div className="num tooltip-value">{fmtMoney(start)}</div></>
      case 'median': return <><div className="chart-tooltip-title">Median final value</div><div className="num tooltip-value">{fmtMoney(median)}</div></>
      case 'bar': return (
        <>
          <div className="chart-tooltip-title num">{binTitle(tooltip.bin)}</div>
          <div className="num tooltip-value">{fmtInt(tooltip.bin.count)} path{tooltip.bin.count === 1 ? '' : 's'}</div>
          <div className="num">{fmtPct(tooltip.bin.count / values.length)} of simulations</div>
        </>
      )
      default: return null
    }
  }

  return (
    <div className="histogram">
      <div className="legend">
        <span className="legend-item"><span className="marker" style={{ color: 'rgb(246 241 234 / 0.4)' }} />Simulated years</span>
        <span className="legend-item"><span className="marker" style={{ color: 'var(--loss)' }} />Ended below the start</span>
        <span className="legend-item"><span className="legend-line" style={{ color: 'var(--text-1)' }} />Median</span>
        <span className="legend-item"><span className="legend-line" data-dash="" style={{ color: 'var(--text-3)' }} />Start</span>
      </div>

      <div className="histogram-canvas" style={{ height: HEIGHT }}>
        {pending ?? (enough ? (
          <canvas
            ref={setCanvasNode}
            {...(supportsHover ? { onMouseMove: handleMove, onMouseLeave: () => setTooltip(null) } : { onClick: handleTap })}
            aria-label={`Histogram of ${fmtInt(values.length)} simulated final values`}
            role="img"
          />
        ) : (
          <ChartEmpty>Not enough simulated outcomes to draw a distribution</ChartEmpty>
        ))}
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
    </div>
  )
}
