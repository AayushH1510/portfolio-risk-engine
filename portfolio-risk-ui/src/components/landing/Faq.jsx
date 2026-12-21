import SectionFrame from './SectionFrame'

// Native <details>: works and stays readable without JavaScript.
export default function Faq({ block }) {
  return (
    <section id={block.id} className="site-section" style={{ paddingTop: 0 }}>
      <SectionFrame index={block.index} label={block.label}>
        <div className="site-faq">
          {block.items.map(item => (
            <details key={item.question}>
              <summary><span className="type-headingXS">{item.question}</span></summary>
              <p className="type-bodyM site-body">{item.answer}</p>
            </details>
          ))}
        </div>
      </SectionFrame>
    </section>
  )
}
