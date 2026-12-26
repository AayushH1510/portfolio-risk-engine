import { memo, useCallback, useEffect, useRef } from 'react'
import useCanvasSize from '../hooks/useCanvasSize'
import { cssVar } from '../lib/cssVar'
import { prefersReducedMotion } from '../lib/pointer'

// Opacity of one strand. Faint enough that a single path reads only at the
// edges and they build up where many overlap (DESIGN.md, Charts).
export const STRAND_ALPHA = { gain: 0.1, loss: 0.13 }
const DURATION = 700 // matches drawIn() in lib/chartTheme.js
const easeInOut = t => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2)
// Faint 1px lines gain nothing from a 3x screen, and each extra pixel costs
// time to fill: the backing store stops at 2x. Likewise a point every 2px is
// as much detail as a 1px line can show, so a narrow chart skips days.
const MAX_DPR = 2
const PX_PER_POINT = 2

// The Monte Carlo fan chart's simulated paths, on a canvas behind the Recharts
// SVG. `plot` is the Recharts plot area's inset from each edge, in px, and
// `domain` its y range, so each strand lands where the summary lines would
// put the same value.
//
// Filling 300 anti-aliased paths is the expensive part, so the reveal is the
// drawing itself: each frame adds the days since the last frame to every
// path, left to right over 700ms, and the work is spread across the frames
// rather than paid up front. A new set of paths (a new run or scenario)
// reveals again; a resize, or reduced motion, draws everything at once.
function McStrands({ strands, domain, lastDay, plot }) {
  const canvasRef = useRef(null)
  const anim = useRef({ strands: null, start: 0, frame: 0 })

  const draw = useCallback((ctx, W, H) => {
    const a = anim.current
    cancelAnimationFrame(a.frame)
    ctx.clearRect(0, 0, W, H)
    const pw = W - plot.left - plot.right
    const ph = H - plot.top - plot.bottom
    if (!strands || !domain || pw <= 0 || ph <= 0 || lastDay <= 0) return

    ctx.save()
    ctx.beginPath()
    ctx.rect(plot.left, plot.top, pw, ph)
    ctx.clip()
    ctx.lineWidth = 1
    const colors = { gain: cssVar('var(--text-1)'), loss: cssVar('var(--loss)') }
    const [lo, hi] = domain
    const sx = pw / lastDay
    const sy = ph / (hi - lo || 1)
    const x = d => plot.left + d * sx
    const y = v => plot.top + (hi - v) * sy
    const step = Math.max(1, Math.ceil(lastDay / (pw / PX_PER_POINT)))

    // Days `from` to `to` of every path. One stroke per path, so overlapping
    // paths add up; consecutive pieces share an end point, never a segment.
    const piece = (from, to) => {
      strands.paths.forEach((p, i) => {
        const end = Math.min(to, p.length - 1)
        if (end <= from) return
        const kind = strands.loss[i] ? 'loss' : 'gain'
        ctx.strokeStyle = colors[kind]
        ctx.globalAlpha = STRAND_ALPHA[kind]
        ctx.beginPath()
        ctx.moveTo(x(from), y(p[from]))
        for (let d = from; d < end;) { d = Math.min(d + step, end); ctx.lineTo(x(d), y(p[d])) }
        ctx.stroke()
      })
    }

    if (a.strands !== strands) {
      a.strands = strands
      a.start = prefersReducedMotion() ? -Infinity : performance.now()
    }
    let drawn = 0
    const paint = now => {
      const t = Math.min(1, Math.max(0, (now - a.start) / DURATION))
      // Whole steps only, so every piece starts on a point the last one ended on.
      const to = t >= 1 ? lastDay : Math.floor((easeInOut(t) * lastDay) / step) * step
      if (to > drawn) { piece(drawn, to); drawn = to }
      if (t < 1) a.frame = requestAnimationFrame(paint)
      else ctx.restore()
    }
    paint(performance.now())
  }, [strands, domain, lastDay, plot])

  useEffect(() => {
    const a = anim.current
    return () => cancelAnimationFrame(a.frame)
  }, [])

  const setCanvasNode = useCanvasSize(canvasRef, draw, MAX_DPR)
  return <canvas ref={setCanvasNode} className="mc-strands" aria-hidden="true" />
}

export default memo(McStrands)
