import { useCallback, useState } from 'react'
import { fmtPct } from '../lib/format'

// The legend that doubles as the series switch, and the tooltip that lists every
// series whether shown or not (DESIGN.md, Charts). `series` is
// [{ key, label, color, dashed }] in legend order.

export function useSeriesToggle(series) {
  const [hidden, setHidden] = useState({})
  // A series can disappear between runs. If only hidden ones are left, show them.
  const allHidden = series.every(s => hidden[s.key])
  const isOn = k => allHidden || !hidden[k]
  const visible = Object.fromEntries(series.map(s => [s.key, isOn(s.key)]))
  const shown = series.filter(s => visible[s.key]).map(s => s.key)
  const toggle = useCallback(k => {
    // One series always stays on.
    if (shown.length === 1 && shown[0] === k) return
    setHidden(h => ({ ...(allHidden ? {} : h), [k]: visible[k] }))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shown.join(), allHidden])
  return { visible, shown, toggle }
}

export function SeriesLegend({ series, visible, onToggle }) {
  const onCount = series.filter(s => visible[s.key]).length
  return (
    <div className="legend" role="group" aria-label="Show or hide lines">
      {series.map(s => (
        <button
          key={s.key}
          type="button"
          className="legend-item legend-toggle"
          aria-pressed={visible[s.key]}
          aria-disabled={visible[s.key] && onCount === 1 ? true : undefined}
          onClick={() => onToggle(s.key)}
        >
          <span className="legend-line" data-dash={s.dashed ? '' : undefined} style={{ color: s.color }} />
          {s.label}
        </button>
      ))}
    </div>
  )
}

// Every series at the hovered point, in legend order. `title` formats the x value.
export function SeriesTooltip({ active, payload, label, series, visible, title }) {
  const row = payload?.[0]?.payload
  if (!active || !row) return null
  return (
    <div className="popover">
      <div className="chart-tooltip-title num">{title(label)}</div>
      {series.map(s => (
        <div key={s.key} className="chart-tooltip-row" data-hidden={visible[s.key] ? undefined : ''}>
          <span className="marker" style={{ color: s.color }} />
          {s.label}
          <span className="num">{fmtPct(row[s.key], { signed: true })}</span>
        </div>
      ))}
    </div>
  )
}
