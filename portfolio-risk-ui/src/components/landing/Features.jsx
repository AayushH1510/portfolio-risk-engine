import { SectionLabel } from './SectionFrame'
import { VISUALS } from './visuals'

function FeatureRow({ feature }) {
  const Visual = VISUALS[feature.visual]
  const visual = <div key="visual" className="preview" data-parallax="0.06"><Visual /></div>
  const copy = (
    <div key="copy">
      <div className="label label-lg">{feature.kicker}</div>
      <h3 className="type-displayS">{feature.heading}</h3>
      <p className="type-bodyL site-body">{feature.body}</p>
      {feature.tags && (
        <ul className="site-tags">{feature.tags.map(tag => <li key={tag} className="pill">{tag}</li>)}</ul>
      )}
    </div>
  )
  return <div data-reveal className="site-feature">{feature.visualSide === 'left' ? [visual, copy] : [copy, visual]}</div>
}

export default function Features({ block }) {
  return (
    <section id={block.id} className="site-section" style={{ paddingBottom: 40 }}>
      <div className="site-wrap">
        <SectionLabel index={block.index} label={block.label} />
        {block.features.map(feature => <FeatureRow key={feature.heading} feature={feature} />)}
      </div>
    </section>
  )
}
