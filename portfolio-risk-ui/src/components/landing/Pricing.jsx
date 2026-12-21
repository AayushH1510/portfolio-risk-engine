import LandingLink from './LandingLink'

// One centred message while the product is free.
export default function Pricing({ block }) {
  return (
    <section id={block.id} className="site-section">
      <div className="site-center" style={{ maxWidth: 640 }}>
        <div className="label label-lg" style={{ marginBottom: 32 }}>{block.index} - {block.label}</div>
        <h2 data-reveal className="type-displayM">{block.heading}</h2>
        <p className="type-lead site-body">{block.lead}</p>
        <div className="site-actions"><LandingLink link={block.action} /></div>
        {block.note && <p className="site-note">{block.note}</p>}
      </div>
    </section>
  )
}
