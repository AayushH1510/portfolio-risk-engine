import { useWindowScroll } from '../hooks/useWindowScroll'
import SectionFrame, { SectionLabel } from '../components/landing/SectionFrame'
import Footer from '../components/landing/Footer'
import LandingLink from '../components/landing/LandingLink'
import { PageNav } from '../components/landing/Nav'
import { landingPage } from '../content/landing'
import { constants, divergencesCallout, dataSourcing, metrics, APP_URL } from '../content/methodology'

// **bold** and `code` in the content. Quoted figures and code are bone, in the
// number font: nothing on this page but links and buttons is mint.
const renderInline = text => text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).map((part, i) => {
  if (part.startsWith('**')) return <strong key={i}>{part.slice(2, -2)}</strong>
  if (part.startsWith('`')) return <code key={i}>{part.slice(1, -1)}</code>
  return part
})

function MetricSection({ metric }) {
  return (
    <section id={metric.id} className="site-section site-section--tight">
      <SectionFrame index={metric.index} label={metric.label}>
        <div className="method-metric">
          <h2 className="type-displayS">{metric.heading}</h2>
          <div className="method-block">
            <div className="label">Standard formula</div>
            <pre>{metric.standard}</pre>
            {metric.standardNote && <p className="type-bodyM site-body">{renderInline(metric.standardNote)}</p>}
          </div>
          <div className="method-block">
            <div className="label">What Varense implements</div>
            <pre data-kind="code">{metric.implementation}</pre>
            <p className="type-bodyM site-body">{renderInline(metric.implementationNote)}</p>
          </div>
          <div className="method-block method-where">
            <div className="label">Where it appears</div>
            <p className="type-bodyS site-body">{renderInline(metric.whereItAppears)}</p>
          </div>
        </div>
      </SectionFrame>
    </section>
  )
}

export default function Methodology() {
  const { brand, footer } = landingPage
  useWindowScroll()

  return (
    <div className="site method">
      <PageNav
        title="Methodology"
        back={{ label: '← Back to overview', href: '/#method' }}
        action={{ label: 'Launch the app', href: APP_URL }}
      />

      <header className="site-section" style={{ paddingBlock: '90px 70px' }}>
        <div className="site-wrap">
          <div className="label label-lg">Technical reference</div>
          <h1 className="type-displayL" style={{ maxWidth: 820, margin: '24px 0' }}>
            Every formula, every constant, exactly as implemented.
          </h1>
          <p className="type-lead site-body" style={{ maxWidth: 700 }}>
            This page exists for readers who want to see the actual arithmetic before trusting a number on a dashboard.
            For every standard metric Varense computes, it states the textbook formula, then what the code literally
            does, pulled from the code directly, not from memory of convention. Where the implementation diverges from
            the textbook version, that divergence is named. Where the code documents why, the reasoning is included.
            Where it doesn't, this page says so rather than inventing one.
          </p>
        </div>
      </header>

      <section className="site-section" style={{ paddingBlock: '0 80px' }}>
        <div className="site-wrap">
          <SectionLabel label="Constants, read directly from the code" />
          <div className="method-grid" data-kind="constants">
            {constants.map(c => (
              <div key={c.label} className="card">
                <div className="label">{c.label}</div>
                <div className="num">{c.value}</div>
                <p className="type-bodyS site-body">{c.note}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="site-section site-section--band" style={{ paddingBlock: 80 }}>
        <div className="site-wrap">
          <h2 className="type-displayM" style={{ maxWidth: 720, marginBottom: 16 }}>
            Five choices worth knowing before you read the rest of this page.
          </h2>
          <p className="type-lead site-body" style={{ maxWidth: 680 }}>
            These aren't buried in a footnote. They shape how nearly every number below should be read.
          </p>
          <div className="method-grid" style={{ marginTop: 56 }}>
            {divergencesCallout.map(d => (
              <div key={d.title} className="card">
                <h3 className="heading">{d.title}</h3>
                <p className="type-bodyS site-body">{renderInline(d.body)}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="site-section site-section--tight">
        <SectionFrame label="Data">
          <div className="method-metric">
            <h2 className="type-displayM">{dataSourcing.heading}</h2>
            {dataSourcing.paragraphs.map(p => <p key={p} className="type-bodyM site-body">{renderInline(p)}</p>)}
          </div>
        </SectionFrame>
      </section>

      {metrics.map(m => <MetricSection key={m.id} metric={m} />)}

      <section className="site-section site-section--tight">
        <div className="site-center" style={{ maxWidth: 560 }}>
          <h2 className="type-displayS">Run it yourself.</h2>
          <p className="type-lead site-body">
            Every figure above is one portfolio away from being checked against your own holdings.
          </p>
          <div className="site-actions"><LandingLink link={{ label: 'Launch the app', href: APP_URL, variant: 'primary' }} /></div>
        </div>
      </section>

      <Footer brand={brand} footer={footer} home="/" />
    </div>
  )
}
