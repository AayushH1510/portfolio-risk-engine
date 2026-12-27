import { what } from '../../content/landing'
import { SAMPLE } from '../../content/sampleData'
import Figure from '../Figure'
import { linePath } from './lines'

const { growth, fall } = SAMPLE
const values = growth.map(p => p.portfolio)
const TOP = 0.03            // room above the highest point
const ZERO = 0.745          // where the start sits; the space below is for the caption
const x = i => (i / (values.length - 1)) * 1000
const y = v => (ZERO - (v / Math.max(...values)) * (ZERO - TOP)) * 1000
const LINE = values.map((v, i) => [x(i), y(v)])
const FALL = LINE.slice(fall[0], fall[1] + 1)

export default function GrowthChart({ progress = 1 }) {
  const [endX, endY] = FALL[FALL.length - 1]
  const stroke = { strokeLinejoin: 'round', vectorEffect: 'non-scaling-stroke' }
  const fallProgress = Math.min(1, Math.max(0, (progress * 1000 - FALL[0][0]) / (endX - FALL[0][0])))
  return (
    <>
      <svg className="home-svg" viewBox="0 0 1000 1000" preserveAspectRatio="none" role="img" aria-label={what.description} fill="none">
        <path d={`M0 ${ZERO * 1000}H1000`} stroke="rgb(246 241 234 / 0.14)" vectorEffect="non-scaling-stroke" />
        <path d={linePath(LINE, progress)} stroke="var(--text-1)" strokeWidth="2" {...stroke} />
        <path d={linePath(FALL, fallProgress)} stroke="var(--loss)" strokeWidth="3.5" {...stroke} />
      </svg>
      <div className="home-gain"><div className="num home-big"><Figure>{what.gain[0]}</Figure></div>{what.gain[1]}</div>
      <div className="home-fall" style={{ left: `${endX / 10}%`, top: `${endY / 10}%` }}><div className="num home-big"><Figure>{what.fall[0]}</Figure></div>{what.fall[1]}</div>
    </>
  )
}
