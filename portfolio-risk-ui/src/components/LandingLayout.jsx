import { Link } from 'react-router-dom'
import { nav, navAction } from '../content/landing'
import Footer from './landing/Footer'
import Nav from './landing/Nav'
import { useWindowScroll } from '../hooks/useWindowScroll'

// Shared layout for /pro, /privacy and /terms: the app's design system
// (DESIGN.md) on ordinary pages that scroll with the window. Styled by the
// "Pages" block in index.css.
export function LandingPage({ children }) {
  useWindowScroll()
  return (
    <div className="page">
      <Nav nav={nav} navAction={navAction} home="/" />
      {children}
      <Footer />
    </div>
  )
}

export function LandingHero({ headline, subhead, ctaLabel = 'Launch app', ctaTo = '/app' }) {
  return (
    <div className="page-hero">
      <h1>{headline}</h1>
      <p>{subhead}</p>
      <Link to={ctaTo} className="btn-primary btn-lg">{ctaLabel}</Link>
    </div>
  )
}

export function LandingFeatureGrid({ features }) {
  return (
    <div className="page-features">
      {features.map(f => (
        <div key={f.title} className="card">
          <h2>{f.title}</h2>
          <p>{f.body}</p>
        </div>
      ))}
    </div>
  )
}

export function LandingHowItWorks({ steps }) {
  return (
    <div className="page-steps">
      <h2 className="label">How it works</h2>
      <ol>
        {steps.map((label, i) => (
          <li key={label}><span className="num" aria-hidden="true">{i + 1}</span>{label}</li>
        ))}
      </ol>
    </div>
  )
}

// ─── Privacy and Terms ─────────────────────────────────────────────────────

export function TrustPage({ title, updated, children }) {
  return (
    <LandingPage>
      <main className="page-prose">
        <h1>{title}</h1>
        <div className="page-updated">Last updated {updated}</div>
        {children}
      </main>
    </LandingPage>
  )
}

export function TrustSection({ heading, children }) {
  return (
    <section>
      <h2 className="heading">{heading}</h2>
      {children}
    </section>
  )
}
