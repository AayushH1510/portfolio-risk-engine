// Shapes for the landing page's static SVG charts. Points are [x, y] in the
// chart's own viewBox, left to right.
const f = n => Number(n.toFixed(1))

// `progress` (0 to 1) stops the line that far across. The charts pass 1 for now; it
// is there for an animation to drive.
export function linePath(points, progress = 1) {
  const end = points[0][0] + (points[points.length - 1][0] - points[0][0]) * progress
  let d = ''
  for (let i = 0; i < points.length; i++) {
    let [x, y] = points[i]
    if (x > end) {
      const [px, py] = points[i - 1]
      y = py + ((y - py) * (end - px)) / (x - px)
      x = end
    }
    d += `${i ? 'L' : 'M'}${f(x)} ${f(y)}`
    if (x >= end) break
  }
  return d
}

// fan.json keeps a path as its first value and the change to each next point.
export function undelta(deltas, unit) {
  let v = 0
  return deltas.map(d => (v += d) * unit)
}
