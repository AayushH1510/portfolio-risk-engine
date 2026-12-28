// Weights are fractions that sum to 1. These helpers turn them into the whole
// percents and whole dollars the sidebar shows. The last holding always takes
// the rounding remainder, so what is on screen adds up exactly.

export function equalWeights(n) {
  const each = 1 / n
  return Array.from({ length: n }, (_, i) => (i === n - 1 ? 1 - each * (n - 1) : each))
}

// The same split in whole percents: 33/33/34 for three.
export function evenPercents(n) {
  const each = Math.floor(100 / n)
  return Array.from({ length: n }, (_, i) => (i === n - 1 ? 100 - each * (n - 1) : each) / 100)
}

// The split a landing page link opens with: 34/33/33, as in the page's own example,
// so the figures there and in the app agree.
export const linkPercents = n => evenPercents(n).reverse()

// True for an even split that was rounded to whole percents (33/33/34).
export const isEvenSplit = weights => Math.max(...weights) - Math.min(...weights) < 0.0101

export function wholePercents(weights) {
  const out = weights.slice(0, -1).map(w => Math.round(w * 100))
  return [...out, Math.max(0, 100 - out.reduce((a, b) => a + b, 0))]
}

export function wholeDollars(weights, value) {
  const out = weights.slice(0, -1).map(w => Math.floor(w * value + 1e-6))
  return [...out, value - out.reduce((a, b) => a + b, 0)]
}
