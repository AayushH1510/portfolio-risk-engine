import SectionFrame from './SectionFrame'

export default function Cards({ block }) {
  return (
    <section id={block.id} className="site-section">
      <SectionFrame index={block.index} label={block.label}>
        <h2 className="type-displayM" style={{ maxWidth: 800 }}>{block.heading}</h2>
        <div className="site-cards">
          {block.cards.map(card => (
            <div key={card.ordinal} data-reveal className="card">
              <div className="num site-ordinal">{card.ordinal}</div>
              <h3 className="type-headingS">{card.title}</h3>
              <p className="type-bodyS site-body">{card.body}</p>
            </div>
          ))}
        </div>
      </SectionFrame>
    </section>
  )
}
