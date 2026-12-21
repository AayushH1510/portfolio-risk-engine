// The Correlation metric: the average correlation between each pair of
// holdings, from −1 to 1. The API also sends a 0-100 score built from it, which
// is shown nowhere.
import { isNum } from './format.js'

// null for a single holding: it has no pair, and the API sends 0 for it.
export function averageCorrelation(data) {
  const d = data?.diversification_score
  return isNum(d?.avg_pairwise_corr) && d.label !== 'Single asset' ? d.avg_pairwise_corr : null
}

// Judged on the two decimals shown, so 0.604 reads "0.60" and "Moderate".
export function correlationLevel(v) {
  if (!isNum(v)) return null
  const shown = Math.round(v * 100) / 100
  return shown < 0.3 ? 'Low' : shown <= 0.6 ? 'Moderate' : 'High'
}
