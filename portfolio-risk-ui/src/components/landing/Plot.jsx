// The static charts on the landing page. Recharts and the canvas charts stay in
// the app; these draw the same data in the same styles (lib/chartTheme.js) as one
// SVG stretched over the plot area. Positions are fractions, 0 to 1, from the
// bottom left. Text and markers are HTML, so they never stretch.
const W = 1000, H = 1000
const px = x => (x * W).toFixed(1)
const py = y => ((1 - y) * H).toFixed(1)

export const scale = (lo, hi) => v => (v - lo) / (hi - lo)

const points = list => list.map(([x, y], i) => `${i ? 'L' : 'M'}${px(x)} ${py(y)}`).join('')

export function PlotLine({ data, series }) {
  return <path d={points(data)} fill="none" stroke={series.stroke} strokeOpacity={series.strokeOpacity} strokeWidth={series.strokeWidth} strokeDasharray={series.strokeDasharray} strokeLinejoin="round" />
}

// Between two lines, or down to `base` when there is one.
export function PlotArea({ data, to, base = 0, fill }) {
  const back = to ? [...to].reverse() : [[data[data.length - 1][0], base], [data[0][0], base]]
  return <path d={`${points([...data, ...back])}Z`} fill={fill} />
}

export function PlotBar({ x0, x1, y, fill }) {
  return <path d={`M${px(x0)} ${py(0)}V${py(y)}H${px(x1)}V${py(0)}Z`} fill={fill} stroke="var(--surface-2)" strokeWidth="1" />
}

// xTicks and yTicks: [{ at, label }]. `marks` is HTML laid over the plot.
export default function Plot({ height, xTicks, yTicks, marks, children }) {
  return (
    <div className="plot num" style={{ minHeight: height }}>
      <div className="plot-area">
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
          {yTicks.map(t => <path key={t.at} d={`M0 ${py(t.at)}H${W}`} stroke="var(--line-1)" />)}
          {children}
        </svg>
        {yTicks.map(t => <span key={t.at} className="plot-y" style={{ top: `${(1 - t.at) * 100}%` }}>{t.label}</span>)}
        {xTicks.map(t => <span key={t.at} className="plot-x" style={{ left: `${t.at * 100}%` }}>{t.label}</span>)}
        {marks}
      </div>
    </div>
  )
}
