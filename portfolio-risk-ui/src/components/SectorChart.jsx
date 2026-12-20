import InsightBox from './InsightBox'
import MetricTooltip from './MetricTooltip'
import { EMPTY, fmtPct } from '../lib/format'

const TITLE = <div className="label label-line"><MetricTooltip metricKey="sector_exposure">Sector exposure</MetricTooltip></div>

// Share of the portfolio in each sector, one bar per row of
// lib/sectorExposure.js. Every row is labelled in full, so bars in HTML
// rather than a chart: the labels wrap and the card grows with its rows.
export default function SectorChart({ sectorData, loading }) {
  if (loading) {
    return (
      <div className="card chart-card" role="status" aria-label="Loading sector exposure">
        {TITLE}
        <div className="sector-rows" aria-hidden="true">
          {[60, 40].map(w => <span key={w} className="skeleton" style={{ width: `${w}%`, height: 18 }} />)}
        </div>
      </div>
    )
  }

  if (sectorData == null) {
    return (
      <div className="card chart-card">
        {TITLE}
        <div className="state-box"><span className="num">{EMPTY}</span>Sector data isn't available right now.</div>
      </div>
    )
  }

  // A holding set to 0% still has a row, but a bar with no length reads as a
  // rendering fault, so it is left out.
  const rows = sectorData.filter(d => d.weight > 0)

  // Only when nothing can be classified for good. A temporary failure keeps its
  // own row: calling that "funds and ETFs" would be wrong.
  if (rows.every(d => d.kind === 'unclassified')) {
    return (
      <div className="card chart-card">
        {TITLE}
        <InsightBox
          label="Not applicable"
          text="Your portfolio is made up of funds and ETFs, which each hold many companies across different sectors, so a single sector breakdown doesn't apply. Sector exposure works best with individual stock holdings."
        />
      </div>
    )
  }

  // Largest first (buildSectorRows sorts them). Bars are bone, fainter as they
  // get smaller; a holding whose sector couldn't be loaded shows the empty
  // state in place of a bar.
  const widest = Math.max(...rows.map(d => d.weight))
  return (
    <div className="card chart-card">
      {TITLE}
      <div className="sector-rows">
        {rows.map(d => (
          <div key={d.sector} className="sector-row" data-kind={d.kind} title={d.tickers?.join(', ')}>
            <span>{d.sector}</span>
            {d.kind === 'unavailable' ? (
              <span className="sector-empty"><span className="num">{EMPTY}</span>No sector data</span>
            ) : (
              <span className="sector-bar">
                <span style={{ width: `${(d.weight / widest) * 100}%`, opacity: d.kind === 'unclassified' ? 0.3 : 0.4 + 0.6 * (d.weight / widest) }} />
              </span>
            )}
            <span className="num">{fmtPct(d.weight, { digits: 0 })}</span>
          </div>
        ))}
      </div>
    </div>
  )
}
