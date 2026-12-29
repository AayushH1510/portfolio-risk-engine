// The opening of the 2008 line: it climbs and slows into the peak, falls faster and
// faster, stops for a beat at the low, then recovers. All times in milliseconds.
const WAIT = 350, CLIMB = 900, FALL = 1050, BEAT = 300, RECOVER = 1400

export const HERO_DRAW_MS = WAIT + CLIMB + FALL + BEAT + RECOVER

const clamp = t => Math.min(1, Math.max(0, t))
const easeOut = t => 1 - (1 - t) ** 2
const easeIn = t => t ** 1.7

// How far across the chart the line is (0 to 1). `peak` and `low` are where those days sit.
export function heroProgress(ms, { peak, low }) {
  let t = ms - WAIT
  if (t < CLIMB) return peak * easeOut(clamp(t / CLIMB))
  t -= CLIMB
  if (t < FALL) return peak + (low - peak) * easeIn(t / FALL)
  t -= FALL + BEAT
  if (t < RECOVER) return low + (1 - low) * easeOut(clamp(t / RECOVER))
  return 1
}

// The line's value on a day, between the recorded points either side.
export function valueAt(points, day) {
  const i = points.findIndex(p => p[0] >= day)
  if (i <= 0) return points.at(i)[1]
  const [[a, from], [b, to]] = [points[i - 1], points[i]]
  return from + ((to - from) * (day - a)) / (b - a)
}
