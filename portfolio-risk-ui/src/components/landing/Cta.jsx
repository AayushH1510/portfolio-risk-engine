import LandingLink from './LandingLink'

export default function Cta({ block }) {
  return (
    <section className="site-section site-section--band">
      <div className="site-center">
        <h2 className="type-displayL">{block.heading}</h2>
        <p className="type-lead site-body">{block.lead}</p>
        <div className="site-actions">
          {block.actions.map(link => <LandingLink key={link.href} link={link} />)}
        </div>
      </div>
    </section>
  )
}
