import { Link } from 'react-router-dom'
import '../app-fonts.css'
import Logo from './Logo'
import { useWindowScroll } from '../hooks/useWindowScroll'

// Shared layout for /pro, /privacy and /terms: the app's design system
// (DESIGN.md) on ordinary pages that scroll with the window. Styled by the
// "Pages" block in index.css.
export function LandingPage({ children }) {
  useWindowScroll()
  return <div className="page">{children}</div>
}

export function LandingHeader({ crossLinkLabel, crossLinkTo }) {
  return (
    <header className="page-header">
      <Link to="/" className="page-brand"><Logo variant="horizontal" size={36} /></Link>
      <div className="page-nav">
        <Link to={crossLinkTo} className="page-link">{crossLinkLabel}</Link>
        <Link to="/app" className="btn-outline btn-md">Launch app</Link>
      </div>
    </header>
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

export function LandingFooter() {
  return (
    <footer className="page-footer">
      <span>Varense - educational tool only. Not financial advice. Past performance does not guarantee future results.</span>
      <span className="page-footer-links">
        <Link to="/privacy">Privacy</Link>
        <Link to="/terms">Terms</Link>
      </span>
    </footer>
  )
}

// ─── Privacy and Terms ─────────────────────────────────────────────────────

export function TrustPage({ title, updated, children }) {
  return (
    <LandingPage>
      <LandingHeader crossLinkLabel="← Back to Varense" crossLinkTo="/" />
      <main className="page-prose">
        <h1>{title}</h1>
        <div className="page-updated">Last updated {updated}</div>
        {children}
      </main>
      <LandingFooter />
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
