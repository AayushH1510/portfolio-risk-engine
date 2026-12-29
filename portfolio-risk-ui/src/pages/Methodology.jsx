import { useEffect, useRef } from 'react'
import { usePageMeta } from '../hooks/usePageMeta'
import { useWindowScroll } from '../hooks/useWindowScroll'
import Footer from '../components/landing/Footer'
import Formula from '../components/landing/Formula'
import { PageNav, useCurrentSection } from '../components/landing/Nav'
import { APP_URL, disclaimer, groups, intro, meta, settings } from '../content/methodology'

const LINKS = groups.flatMap(g => g.items).map(m => ({ href: `#${m.id}` }))
// Just below where a linked measure lands, so the one you jumped to is the one marked.
const READING_LINE = () => 180

// `figures` in the content are set in the number font.
const withFigures = text => text.split(/`([^`]+)`/g).map((t, i) => (i % 2 ? <span key={i} className="num">{t}</span> : t))

function Index() {
  const current = useCurrentSection(LINKS, true, READING_LINE)
  const nav = useRef(null)
  // On a short screen the index scrolls too: keep the marked link in it. Not
  // scrollIntoView, which could move the page as well.
  useEffect(() => {
    const link = nav.current.querySelector('[aria-current]')
    if (!link) return
    const [box, at] = [nav.current, link].map(e => e.getBoundingClientRect())
    if (at.top < box.top || at.bottom > box.bottom) nav.current.scrollTop += at.top - box.top - box.height / 2
  }, [current])
  return (
    <nav ref={nav} className="method-index" aria-label="On this page">
      {groups.map(g => (
        <div key={g.id}>
          <a className="method-group" href={`#${g.id}`}>{g.title}</a>
          <ul>{g.items.map(m => <li key={m.id}><a href={`#${m.id}`} aria-current={current === `#${m.id}` ? 'true' : undefined}>{m.name}</a></li>)}</ul>
        </div>
      ))}
    </nav>
  )
}

function Measure({ m }) {
  return (
    <section id={m.id} className="method-entry">
      <h3 className="type-headingM">{m.name}</h3>
      <p>{m.plain}</p>
      {m.formula && <Formula parts={m.formula} />}
      {m.example && <p className="method-example">In the example{m.example.startsWith('(') ? ': ' : ', '}{withFigures(m.example)}</p>}
      {m.choice && <p className="method-choice"><span>Our choice:</span> {m.choice}</p>}
      {m.id === 'settings' && <dl className="method-settings">{settings.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>}
      {m.detail && (
        <details className="method-more">
          <summary>{m.code ? 'Full detail and code' : 'Full detail'}</summary>
          <div className="method-detail">
            {m.detail.map(t => <p key={t}>{t}</p>)}
            {m.code && <pre tabIndex={0}>{m.code}</pre>}
            {m.where && <p>In the app: {m.where}</p>}
          </div>
        </details>
      )}
    </section>
  )
}

export default function Methodology() {
  useWindowScroll()
  usePageMeta(meta)
  return (
    <div className="site method">
      <PageNav title="Methodology" back={{ label: '← Back to overview', href: '/#method' }} action={{ label: 'Open the app', href: APP_URL }} />
      <header className="site-wrap method-head">
        <h1 className="type-displayM">{intro.heading.map((line, i) => <span key={line}>{i > 0 && ' '}{line}</span>)}</h1>
        <p>{intro.body}</p>
      </header>
      <div className="site-wrap method-cols">
        <Index />
        <main>
          {groups.map(g => (
            <section key={g.id} id={g.id} className="method-group-block">
              <h2 className="type-displayQ">{g.title}</h2>
              {g.items.map(m => <Measure key={m.id} m={m} />)}
            </section>
          ))}
          <p className="method-end">{disclaimer}</p>
        </main>
      </div>
      <Footer />
    </div>
  )
}
