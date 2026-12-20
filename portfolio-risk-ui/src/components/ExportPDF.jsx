import { useEffect } from 'react'
import { DownloadIcon } from './Icons'

// The actual report-building logic (a genuinely large function, though not
// a heavy dependency in itself — see lib/exportPdfReport.js's own comment)
// is dynamically imported on click, not statically imported here, so the
// /app bundle doesn't pay for it on every load of a feature only some
// users ever click. ExportMenu.jsx's own two PDF menu items do the
// identical dynamic imports rather than sharing static ones, for the same
// reason.
export default function ExportPDF({ data, tickers, weights, portfolioValue, sectorData, comparison, stressTestData, valuationData }) {
  // Preloaded once a run's results are on screen — this component only ever
  // renders once hasRun is true (see Sidebar.jsx's hasRun-gated block, the
  // single mount point on phone and desktop alike), so by the time someone
  // actually taps either button, the matching module is already cached and
  // the pop-up opens almost immediately instead of waiting on a fresh
  // import() first.
  useEffect(() => {
    import('../lib/exportPdfReport')
    import('../lib/exportFullReportPdf')
  }, [])

  if (!data) return null

  const handleSummary = async () => {
    const { runExportPDF } = await import('../lib/exportPdfReport')
    runExportPDF({ data, tickers, weights })
  }

  const handleFullReport = async () => {
    const { runExportFullReportPDF } = await import('../lib/exportFullReportPdf')
    runExportFullReportPDF({ data, tickers, weights, portfolioValue, sectorData, comparison, stressTestData, valuationData })
  }

  return (
    <>
      <button type="button" className="btn-quiet" onClick={handleSummary}><DownloadIcon size={14} />Summary PDF</button>
      <button type="button" className="btn-quiet" onClick={handleFullReport}><DownloadIcon size={14} />Full report PDF</button>
    </>
  )
}
