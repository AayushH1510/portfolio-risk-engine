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
