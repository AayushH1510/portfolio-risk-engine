import SectionFrame from './SectionFrame'

export default function Steps({ block }) {
  return (
    <section id={block.id} className="site-section site-section--band">
      <SectionFrame index={block.index} label={block.label}>
        <h2 className="type-displayM" style={{ maxWidth: 700 }}>{block.heading}</h2>
        <ol className="site-steps">
          {block.steps.map(step => (
            <li key={step.ordinal} data-reveal className="site-step">
              <span className="num" aria-hidden="true">{step.ordinal}</span>
              <div>
                <h3 className="type-headingM">{step.title}</h3>
                <p className="type-bodyM site-body">{step.body}</p>
              </div>
              <div className="num site-step-detail">{step.annotation.join('\n')}</div>
            </li>
          ))}
        </ol>
      </SectionFrame>
    </section>
  )
}
