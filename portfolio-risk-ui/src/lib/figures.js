// Splits prose into text, figures and formulas, so the numbers in it can be set
// in the number font like every other number. Years, ordinals ("5th") and names
// ("S&P 500") are words and stay in the body font.
const FORMULA = String.raw`\([A-Z][^()]* [−/] [^()]*\)(?:\^\([^()]*\))?(?: [−/] (?:\d+|[A-Z]\w+(?: [A-Z]\w+| of [A-Z]\w+)*))?`
const FIGURE  = String.raw`(?<!S&P )(?<![\w.,])[+-]?√?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?(?!\w|[.,]\d)`
const PATTERN = new RegExp(`(?<formula>${FORMULA})|${FIGURE}`, 'g')

export function splitFigures(text) {
  const parts = []
  let at = 0
  for (const m of text.matchAll(PATTERN)) {
    if (m.index > at) parts.push({ type: 'text', text: text.slice(at, m.index) })
    parts.push({ type: m.groups.formula ? 'formula' : 'figure', text: m[0] })
    at = m.index + m[0].length
  }
  if (at < text.length) parts.push({ type: 'text', text: text.slice(at) })
  return parts
}
