import { useCallback, useMemo, useRef, useState } from 'react'
import { cssVar } from '../lib/cssVar'
import { niceTicks, placePointLabels } from '../lib/canvasLabels'
import { efficientBoundary, rampCss } from '../lib/frontier'
import useCanvasSize from '../hooks/useCanvasSize'
import { supportsHover } from '../lib/pointer'
import { fmtPct, fmtRatio, isNum } from '../lib/format'

const FONT = '10px'
const MARK = 5            // half-size of a marker square
const CELL = 3            // screen-space dedup cell, px
const TOUCH_RADIUS = 22   // 44px tap target for the three markers

// Every simulated mix as a small square coloured by Sharpe ratio, the
// efficient boundary as a bone line, and three labelled markers: the
// best-Sharpe mix (bone), the lowest-risk mix (bone outline) and yours
// (--caution). DESIGN.md, Charts.
export default function FrontierChart({ ef, you }) {
  const canvasRef = useRef(null)
  const geomRef = useRef(null)
  const [tooltip, setTooltip] = useState(null)

  const { vols, returns, sharpes } = ef
  const curve = useMemo(() => efficientBoundary(vols, returns), [vols, returns])
  const sRange = useMemo(() => {
    let lo = Infinity, hi = -Infinity
    for (const s of sharpes) { if (s < lo) lo = s; if (s > hi) hi = s }
    return { lo, hi }
  }, [sharpes])
  const tOf = s => (sRange.hi > sRange.lo ? (s - sRange.lo) / (sRange.hi - sRange.lo) : 0.5)

  const markers = useMemo(() => [
    isNum(you?.vol) && isNum(you?.ret) && { key: 'you', label: 'Your mix', vol: you.vol, ret: you.ret, sharpe: you.sharpe, color: 'var(--caution)', style: 'fill' },
    isNum(ef.max_sharpe_vol) && { key: 'optimal', label: 'Best Sharpe', vol: ef.max_sharpe_vol, ret: ef.max_sharpe_return, sharpe: ef.max_sharpe_sharpe, color: 'var(--text-1)', style: 'fill' },
    isNum(ef.min_vol_vol) && { key: 'minvar', label: 'Lowest risk', vol: ef.min_vol_vol, ret: ef.min_vol_return, sharpe: null, color: 'var(--text-1)', style: 'outline' },
  ].filter(Boolean), [ef, you])

  const draw = useCallback((ctx, W, H) => {
    ctx.clearRect(0, 0, W, H)
    const num = cssVar('var(--font-num)')
    ctx.font = `${FONT} ${num}`

    let minV = Infinity, maxV = -Infinity, minR = Infinity, maxR = -Infinity
    const take = (v, r) => { if (v < minV) minV = v; if (v > maxV) maxV = v; if (r < minR) minR = r; if (r > maxR) maxR = r }
    for (let i = 0; i < vols.length; i++) take(vols[i], returns[i])
    for (const m of markers) take(m.vol, m.ret)
    const padV = (maxV - minV || 0.01) * 0.06
    const padR = (maxR - minR || 0.01) * 0.08
    minV -= padV; maxV += padV; minR -= padR; maxR += padR

    const yTicks = niceTicks(minR, maxR, 5)
    const rStep = yTicks.length > 1 ? yTicks[1] - yTicks[0] : 0.01
    const digitsFor = step => (step * 100 >= 0.999 ? 0 : step * 100 >= 0.099 ? 1 : 2)
    const yText = v => fmtPct(v, { digits: digitsFor(rStep) })
    const yLabelW = Math.max(...yTicks.map(v => ctx.measureText(yText(v)).width), 20)
    const PAD = { top: 10, right: 12, bottom: 40, left: Math.ceil(yLabelW) + 22 }
    const PW = W - PAD.left - PAD.right
    const PH = H - PAD.top - PAD.bottom
    const toX = v => PAD.left + ((v - minV) / (maxV - minV)) * PW
    const toY = r => PAD.top + (1 - (r - minR) / (maxR - minR)) * PH

    // Gridlines and y labels.
    const text3 = cssVar('var(--text-3)')
    ctx.strokeStyle = cssVar('var(--line-1)')
    ctx.lineWidth = 1
    ctx.fillStyle = text3
    ctx.textAlign = 'right'
    ctx.textBaseline = 'middle'
    for (const v of yTicks) {
      const y = Math.round(toY(v)) + 0.5
      ctx.beginPath(); ctx.moveTo(PAD.left, y); ctx.lineTo(PAD.left + PW, y); ctx.stroke()
      ctx.fillText(yText(v), PAD.left - 8, y)
    }

    // X labels: round ticks, skipped when they would touch.
    const xTicks = niceTicks(minV, maxV, Math.max(2, Math.floor(PW / 70)))
    const vStep = xTicks.length > 1 ? xTicks[1] - xTicks[0] : 0.01
    ctx.textAlign = 'left'
    ctx.textBaseline = 'alphabetic'
    let lastEnd = -Infinity
    for (const v of xTicks) {
      const t = fmtPct(v, { digits: digitsFor(vStep) })
      const w = ctx.measureText(t).width
      const start = Math.min(Math.max(toX(v) - w / 2, PAD.left - 4), W - w)
      if (start < lastEnd + 10) continue
      ctx.fillText(t, start, PAD.top + PH + 16)
      lastEnd = start + w
    }
    ctx.textAlign = 'center'
    ctx.fillText('Risk (volatility, a year)', PAD.left + PW / 2, H - 4)
    ctx.save()
    ctx.translate(10, PAD.top + PH / 2)
    ctx.rotate(-Math.PI / 2)
    ctx.fillText('Return (a year)', 0, 0)
    ctx.restore()

    // The cloud: one square per 3px cell, the highest Sharpe wins, drawn from
    // low to high Sharpe so the best mixes sit on top.
    const cells = new Map()
    for (let i = 0; i < vols.length; i++) {
      const px = toX(vols[i]), py = toY(returns[i])
      const key = `${Math.round(px / CELL)},${Math.round(py / CELL)}`
      const prev = cells.get(key)
      if (!prev || sharpes[i] > prev.s) cells.set(key, { px, py, v: vols[i], r: returns[i], s: sharpes[i] })
    }
    const dots = [...cells.values()].sort((a, b) => a.s - b.s)
    const size = PW >= 600 ? 3 : 2
    for (const d of dots) {
      ctx.fillStyle = rampCss(tOf(d.s))
      ctx.fillRect(Math.round(d.px - size / 2), Math.round(d.py - size / 2), size, size)
    }

    // The efficient boundary.
    if (curve.length > 1) {
      ctx.strokeStyle = 'rgb(246 241 234 / 0.75)'
      ctx.lineWidth = 1.5
      ctx.lineJoin = 'round'
      ctx.beginPath()
      curve.forEach((p, i) => (i ? ctx.lineTo(toX(p.v), toY(p.r)) : ctx.moveTo(toX(p.v), toY(p.r))))
      ctx.stroke()
    }

    // Markers, then their labels placed clear of each other and the markers.
    const bg = cssVar('var(--bg)')
    const card = cssVar('var(--surface-2)')
    const placedMarkers = markers.map(m => ({ ...m, x: toX(m.vol), y: toY(m.ret) }))
    for (const m of [...placedMarkers].reverse()) {
      const c = cssVar(m.color)
      const x = Math.round(m.x) - MARK, y = Math.round(m.y) - MARK
      if (m.style === 'outline') {
        ctx.fillStyle = card
        ctx.fillRect(x, y, MARK * 2, MARK * 2)
        ctx.strokeStyle = c
        ctx.lineWidth = 1.5
        ctx.strokeRect(x + 0.75, y + 0.75, MARK * 2 - 1.5, MARK * 2 - 1.5)
      } else {
        ctx.fillStyle = c
        ctx.fillRect(x, y, MARK * 2, MARK * 2)
        ctx.strokeStyle = bg
        ctx.lineWidth = 1.5
        ctx.strokeRect(x - 0.75, y - 0.75, MARK * 2 + 1.5, MARK * 2 + 1.5)
      }
    }
    ctx.font = `500 ${FONT} ${num}`
    const labels = placePointLabels(
      placedMarkers.map(m => ({ ...m, width: ctx.measureText(m.label).width + 8, height: 15, r: MARK + 2 })),
      { left: PAD.left, top: PAD.top, right: PAD.left + PW, bottom: PAD.top + PH },
    )
    ctx.textAlign = 'left'
    ctx.textBaseline = 'alphabetic'
    for (const l of labels) {
      ctx.fillStyle = card
      ctx.fillRect(l.lx, l.ly, l.width, l.height)
      ctx.fillStyle = cssVar(l.color)
      ctx.fillText(l.label, l.lx + 4, l.ly + 11)
    }

    geomRef.current = { PAD, PW, PH, dots, markers: placedMarkers }
  }, [vols, returns, sharpes, curve, markers, sRange])

  const setCanvasNode = useCanvasSize(canvasRef, draw)

  const at = e => {
    const canvas = canvasRef.current
    if (!canvas || !geomRef.current) return null
    const rect = canvas.getBoundingClientRect()
    return [e.clientX - rect.left, e.clientY - rect.top]
  }
  const markerTip = m => ({ left: m.x, top: m.y, title: m.label, color: m.color, vol: m.vol, ret: m.ret, sharpe: m.sharpe })
  const handleMove = e => {
    const p = at(e); if (!p) return
    const [mx, my] = p
    const g = geomRef.current
    const m = g.markers.find(k => Math.abs(k.x - mx) <= MARK + 3 && Math.abs(k.y - my) <= MARK + 3)
    if (m) { setTooltip(markerTip(m)); return }
    let best = null, dist = 8
    for (const d of g.dots) { const dd = Math.hypot(d.px - mx, d.py - my); if (dd < dist) { dist = dd; best = d } }
    setTooltip(best ? { left: best.px, top: best.py, title: 'Simulated mix', color: rampCss(tOf(best.s)), vol: best.v, ret: best.r, sharpe: best.s } : null)
  }
  // Touch resolves to the three markers only, each with a 44px target: the
  // cloud is too dense for a fingertip to pick one dot.
  const handleTap = e => {
    const p = at(e); if (!p) return
    const [mx, my] = p
    const m = geomRef.current.markers.find(k => Math.hypot(k.x - mx, k.y - my) <= TOUCH_RADIUS)
    setTooltip(m ? markerTip(m) : null)
  }

  return (
    <div className="frontier-canvas">
      <canvas
        ref={setCanvasNode}
        {...(supportsHover ? { onMouseMove: handleMove, onMouseLeave: () => setTooltip(null) } : { onClick: handleTap })}
        role="img"
        aria-label={`Scatter of ${vols.length.toLocaleString('en-US')} simulated mixes by risk and return, with the efficient boundary and your mix marked`}
      />
      {tooltip && (
        <div
          className="popover histogram-tooltip"
          style={{
            left: Math.min(Math.max(tooltip.left + 12, 4), (canvasRef.current?.offsetWidth ?? 999) - 170),
            top: Math.max(tooltip.top - 92, 4),
          }}
        >
          <div className="chart-tooltip-title" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span className="marker" style={{ color: tooltip.color }} />{tooltip.title}
          </div>
          <dl className="tooltip-rows">
            <dt>Return</dt><dd className="num">{fmtPct(tooltip.ret)}</dd>
            <dt>Risk</dt><dd className="num">{fmtPct(tooltip.vol)}</dd>
            {isNum(tooltip.sharpe) && <><dt>Sharpe</dt><dd className="num">{fmtRatio(tooltip.sharpe)}</dd></>}
          </dl>
        </div>
      )}
    </div>
  )
}
