// Draws a formula from content/methodology.ts as MathML, which browsers lay out
// themselves and screen readers can read. No library.
const OPERATORS = new Set(['=', '+', '−', '×', '(', ')'])

// Browsers drop the space round an operator inside a fraction, so it is added there.
const inFraction = list => list.flatMap(p => (OPERATORS.has(p) ? [{ space: 1 }, p, { space: 1 }] : [p]))

function part(p, i) {
  if (typeof p === 'string') {
    if (OPERATORS.has(p)) return <mo key={i} {...(!'()'.includes(p) && { form: 'infix', lspace: '0.28em', rspace: '0.28em' })}>{p}</mo>
    return /^\d+$/.test(p) ? <mn key={i}>{p}</mn> : <mtext key={i}>{p}</mtext>
  }
  if (p.space) return <mspace key={i} width="0.28em" />
  if (p.frac) return <mfrac key={i}><mrow>{inFraction(p.frac[0]).map(part)}</mrow><mrow>{inFraction(p.frac[1]).map(part)}</mrow></mfrac>
  if (p.sup) return <msup key={i}><mrow>{p.sup[0].map(part)}</mrow><mrow>{p.sup[1].map(part)}</mrow></msup>
  return <msqrt key={i}>{p.sqrt.map(part)}</msqrt>
}

export default function Formula({ parts }) {
  return <div className="method-formula"><math displaystyle="true">{parts.map(part)}</math></div>
}
