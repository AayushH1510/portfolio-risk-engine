// Label placement for the raw canvas charts, kept apart from drawing so it can
// be tested.

// Round tick values across [min, max], no more than `maxCount` of them.
export function niceTicks(min, max, maxCount) {
  if (!(max > min) || maxCount < 1) return []
  const rough = (max - min) / maxCount
  const power = 10 ** Math.floor(Math.log10(rough))
  const step = [1, 2, 2.5, 5, 10].map(m => m * power).find(s => s >= rough)
  const out = []
  for (let v = Math.ceil(min / step - 1e-9) * step; v <= max + 1e-12; v += step) out.push(Math.abs(v) < step / 1e6 ? 0 : v)
  return out
}

// Decimals a percent axis needs for its step: 0.05 -> 0 (5%), 0.025 -> 1 (2.5%).
export function stepDigits(step) {
  const percent = step * 100
  return [0, 1, 2].find(d => Math.abs(percent - Number(percent.toFixed(d))) < 1e-6) ?? 2
}

// Places labels centred on their x, kept inside [left, right], and moved to
// the next row down whenever one would touch a label already on that row.
// items: [{ x, width, ...}] -> the same items with { start, row }, in input order.
export function stackLabels(items, { left, right, gap = 8 }) {
  const rowsEnd = []
  const placed = items
    .map((item, i) => ({ ...item, i }))
    .sort((a, b) => a.x - b.x)
    .map(item => {
      const start = Math.min(Math.max(item.x - item.width / 2, left), right - item.width)
      let row = rowsEnd.findIndex(end => start >= end + gap)
      if (row < 0) row = rowsEnd.length
      rowsEnd[row] = start + item.width
      return { ...item, start, row }
    })
  return placed.sort((a, b) => a.i - b.i).map(({ i, ...rest }) => rest)
}

const overlap = (a, b) => Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)) * Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y))

// Labels beside chart points (scatter markers). In the order given, each
// label tries above, below, right and left of its point, then further above
// and below, and takes the first spot that stays inside the bounds and
// touches neither a label already placed nor any point's marker. If none is
// free it takes the spot with the least overlap.
// items: [{ x, y, width, height, r }] -> the same items with { lx, ly } (top-left).
export function placePointLabels(items, { left, top, right, bottom, gap = 4 }) {
  const markers = items.map(it => ({ x: it.x - it.r, y: it.y - it.r, w: it.r * 2, h: it.r * 2 }))
  const placed = []
  return items.map(it => {
    const { x, y, width: w, height: h, r } = it
    const spots = [
      [x - w / 2, y - r - gap - h],
      [x - w / 2, y + r + gap],
      [x + r + gap, y - h / 2],
      [x - r - gap - w, y - h / 2],
    ]
    for (let k = 1; k <= 3; k++) {
      spots.push([x - w / 2, y - r - gap - h - k * (h + gap)])
      spots.push([x - w / 2, y + r + gap + k * (h + gap)])
    }
    let best = null
    for (const [sx, sy] of spots) {
      const rect = {
        x: Math.min(Math.max(sx, left), right - w),
        y: Math.min(Math.max(sy, top), bottom - h),
        w, h,
      }
      const hit = [...placed, ...markers].reduce((sum, o) => sum + overlap(rect, o), 0)
      if (!best || hit < best.hit) best = { rect, hit }
      if (hit === 0) break
    }
    placed.push(best.rect)
    return { ...it, lx: best.rect.x, ly: best.rect.y }
  })
}
