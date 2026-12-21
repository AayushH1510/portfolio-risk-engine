import SectionFrame from './SectionFrame'
import LandingLink from './LandingLink'

export default function Pillars({ block }) {
  return (
    <section id={block.id} className="site-section site-section--band">
      <SectionFrame index={block.index} label={block.label}>
        <h2 className="type-displayM" style={{ maxWidth: 720 }}>{block.heading}</h2>
        <div className="site-pillars">
          {block.pillars.map(pillar => (
            <div key={pillar.title} data-reveal>
              <h3 className="heading">{pillar.title}</h3>
              <p className="type-bodyM site-body">{pillar.body}</p>
            </div>
          ))}
        </div>
        {block.moreLink && <div className="site-more"><LandingLink link={block.moreLink} /></div>}
      </SectionFrame>
    </section>
  )
}
