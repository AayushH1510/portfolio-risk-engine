import { fmtPct } from '../lib/format'

// Markers are 6px squares. Recharts passes cx, cy and the series colour.
export function SquareMarker({ cx, cy, fill }) {
  if (cx == null || cy == null) return null
  return <rect x={cx - 3} y={cy - 3} width={6} height={6} fill={fill} />
}

// Every chart's tooltip. `format` turns a value into text; `label` is the x value.
export function ChartTooltip({ active, payload, label, format = fmtPct }) {
  if (!active || !payload?.length) return null
  return (
    <div className="popover">
      {label != null && <div className="chart-tooltip-title num">{label}</div>}
      {payload.filter(p => p.type !== 'none').map(p => (
        <div key={p.name} className="chart-tooltip-row">
          <span className="marker" style={{ color: p.color }} />
          {p.name}
          <span className="num">{format(p.value)}</span>
        </div>
      ))}
    </div>
  )
}

// A chart area's empty state: a dash and a one-line reason, same size as the chart.
export function ChartEmpty({ children }) {
  return <div className="chart-empty"><span className="num">—</span>{children}</div>
}
