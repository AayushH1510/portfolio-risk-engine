import { Fragment, useRef } from 'react'
import tokens from '../../../design/tokens.json'
import { useSmokeField } from '../../hooks/useSmokeField'
import { prefersReducedMotion } from '../../lib/pointer'
import { SAMPLE, SAMPLE_CAPTION } from '../../content/sampleData'
import { dashboardMetrics } from '../../lib/dashboard'
import MetricCard, { MetricRow } from '../MetricCard'
import LandingLink from './LandingLink'

const { primary, secondary } = dashboardMetrics(SAMPLE.data)

export default function Hero({ block }) {
  const canvasRef = useRef(null)
  useSmokeField(canvasRef, { ...tokens.smoke, reducedMotion: prefersReducedMotion() })
  const metrics = block.metrics.map(key => [...primary, ...secondary].find(m => m.key === key))

  return (
    <section id={block.id} className="site-hero">
      <div className="site-smoke" aria-hidden="true"><canvas ref={canvasRef} /></div>

      <div className="site-wrap">
        <div data-parallax="0.18" className="site-hero-copy">
          <div className="label label-lg">
            <span className="marker" style={{ color: 'var(--text-1)' }} />
            {block.eyebrow.map((text, i) => <Fragment key={text}>{i > 0 && <span aria-hidden="true">/</span>}<span>{text}</span></Fragment>)}
          </div>
          <h1 className="type-displayXL">
            {block.headline.map((seg, i) => (
              <Fragment key={i}>
                {seg.break && <br />}
                {seg.emphasis ? <em>{seg.text}</em> : seg.text}
              </Fragment>
            ))}
          </h1>
          <p className="type-lead site-body">{block.lead}</p>
          <div className="site-actions">
            {block.actions.map(link => <LandingLink key={link.href} link={link} />)}
            {block.reassurance && <span className="site-note">{block.reassurance}</span>}
          </div>
        </div>

        <figure data-parallax="0.08" className="preview site-hero-metrics">
          <MetricRow>
            {metrics.map(m => <MetricCard key={m.key} label={m.label} value={m.format(m.value)} tone={m.tone} sub={m.sub} />)}
          </MetricRow>
          <figcaption className="preview-caption">{SAMPLE_CAPTION}</figcaption>
        </figure>
      </div>
    </section>
  )
}
