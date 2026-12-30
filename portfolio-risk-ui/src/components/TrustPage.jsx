import { nav, navAction } from '../content/landing'
import Footer from './landing/Footer'
import Nav from './landing/Nav'
import { usePageMeta } from '../hooks/usePageMeta'
import { useWindowScroll } from '../hooks/useWindowScroll'

// The shell of /privacy and /terms: the app's design system (DESIGN.md) on an
// ordinary page that scrolls with the window. Styled by the "Pages" block in index.css.
export function TrustPage({ meta, title, updated, children }) {
  useWindowScroll()
  usePageMeta(meta)
  return (
    <div className="page">
      <Nav nav={nav} navAction={navAction} home="/" />
      <main className="page-prose">
        <h1>{title}</h1>
        <div className="page-updated">Last updated {updated}</div>
        {children}
      </main>
      <Footer />
    </div>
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
