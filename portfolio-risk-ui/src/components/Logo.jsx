/**
 * Logo.jsx: the only way to render the Varense logo in the site and app.
 *
 *   <Logo size={23} />                  the name, 23px capitals. The candle stands above
 *                                       that height, so the letters line up with text beside it.
 *   <Logo variant="mark" size={44} />   the V alone, 44px high including the candle.
 *
 * The name takes the text colour. The candle is always --accent.
 */
import { MARK, MARK_BOX, MARK_SMALL, WORDMARK, WORDMARK_BOX } from './logoPaths'

export default function Logo({ variant = 'wordmark', size = 23 }) {
  const mark = variant === 'mark'
  const paths = !mark ? WORDMARK : size <= 24 ? MARK_SMALL : MARK
  const box = mark ? MARK_BOX : WORDMARK_BOX
  const [, , w, h] = box.split(' ').map(Number)
  return (
    <svg className="logo" viewBox={box} width={Math.round((size * w) / h)} height={size} role="img" aria-label="Varense">
      <path fill="currentColor" d={paths.down + (paths.name ?? '')} />
      <path fill="var(--accent)" d={paths.up} />
    </svg>
  )
}
