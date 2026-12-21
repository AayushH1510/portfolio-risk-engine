// The last `days` points of a cumulative-return series, restated as the change
// since the first of them. Returns null when there isn't enough to draw a line.
export function recentChange(series, days = 30) {
  const dates = series?.dates?.slice(-days) ?? []
  const values = series?.values?.slice(-days) ?? []
  if (values.length < 2 || !(1 + values[0] > 0)) return null
  return values.map((v, i) => ({ date: dates[i], change: (1 + v) / (1 + values[0]) - 1 }))
}
