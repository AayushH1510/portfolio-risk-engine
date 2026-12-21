import SectionFrame from './SectionFrame'
import LandingLink from './LandingLink'

// **bold** in the content marks the words to bring forward.
const renderInline = text => text.split(/(\*\*[^*]+\*\*)/g)
  .map((part, i) => (part.startsWith('**') ? <strong key={i}>{part.slice(2, -2)}</strong> : part))

export default function Prose({ block }) {
  return (
    <section id={block.id} className="site-section">
      <SectionFrame index={block.index} label={block.label}>
        <div data-reveal className="site-prose">
          <h2 className="type-displayM">{block.heading}</h2>
          {block.paragraphs.map(p => <p key={p} className="type-lead site-body">{renderInline(p)}</p>)}
          {block.moreLink && <LandingLink link={block.moreLink} />}
        </div>
      </SectionFrame>
    </section>
  )
}
