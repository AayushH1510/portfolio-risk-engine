import { useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { CollapseIcon, ExpandIcon } from './Icons'
import useOverlay from '../hooks/useOverlay'

// A chart in a card with a heading, a legend and a full-screen button. The
// button is always there, disabled until there is a chart, so the head keeps
// its size. Full screen ends by itself if the data goes away (a new run), and
// goes through a portal because an animated ancestor would trap position: fixed.
export default function ChartCard({ title, legend, ready, chart, children }) {
  const [requested, setRequested] = useState(false)
  const expanded = requested && ready
  useEffect(() => { if (!ready) setRequested(false) }, [ready])
  const ref = useRef(null)
  useOverlay(expanded, ref, useCallback(() => setRequested(false), []))

  const card = (
    <section ref={ref} className={`card chart-card${expanded ? ' chart-fullscreen-expanded' : ''}`} aria-label={title}>
      <div className="chart-card-head">
        <div className="chart-card-title">
          <h2 className="heading">{title}</h2>
          <button
            type="button"
            className="chart-expand-btn"
            disabled={!ready}
            onClick={() => setRequested(v => !v)}
            aria-label={expanded ? 'Close full screen chart' : 'Show chart full screen'}
          >
            {expanded ? <CollapseIcon size={12} /> : <ExpandIcon size={12} />}
          </button>
        </div>
        {legend}
      </div>
      <div className="chart-box">{ready ? <div className="chart-fill">{chart}</div> : chart}</div>
      {!expanded && children}
    </section>
  )
  return expanded ? createPortal(card, document.body) : card
}
