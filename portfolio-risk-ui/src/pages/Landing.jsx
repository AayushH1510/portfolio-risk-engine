import { useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { APP_URL, ask, closing, hero, method, nav, navAction, next, questions, what, why } from '../content/landing'
import Crashes from '../components/landing/Crashes'
import Footer from '../components/landing/Footer'
import Hero from '../components/landing/Hero'
import LandingLink from '../components/landing/LandingLink'
import { WhenNear, lazyChart } from '../components/landing/Lazy'
import Nav from '../components/landing/Nav'
import Tour from '../components/landing/Tour'
import Segmented from '../components/Segmented'
import { useWindowScroll } from '../hooks/useWindowScroll'
import { appLink, parseTickers } from '../lib/tickers'
import photoSmall from '../assets/founder/founder-360.webp'
import photoLarge from '../assets/founder/founder-720.webp'
import avifSmall from '../assets/founder/founder-360.avif'
import avifLarge from '../assets/founder/founder-720.avif'

const GrowthChart = lazyChart(() => import('../components/landing/GrowthChart'))
const FanChart = lazyChart(() => import('../components/landing/FanChart'))
const AskChart = lazyChart(() => import('../components/landing/AskCharts'))

function What() {
  return (
    <section id="what" className="site-section">
      <div className="site-wrap">
        <div className="home-split">
          <h2 className="type-displayM">{what.heading}</h2>
          <p className="home-body">{what.body}</p>
        </div>
        <WhenNear className="home-growth"><GrowthChart /></WhenNear>
      </div>
    </section>
  )
}

function NextYear() {
  const [scenario, setScenario] = useState('base')
  return (
    <section id="next" className="site-section home-next">
      <div className="site-wrap">
        <h2 className="type-displayLL">{next.heading}</h2>
        <div className="home-split">
          <p className="home-body">{next.body}</p>
          <Segmented label="Market scenario" options={next.scenarios} value={scenario} onChange={setScenario} />
        </div>
      </div>
      <WhenNear className="home-fan"><FanChart scenario={scenario} /></WhenNear>
    </section>
  )
}

function AskItem({ name }) {
  return (
    <div className={`home-ask-${name}`}>
      <WhenNear className="home-ask-chart"><AskChart name={name} /></WhenNear>
      <h3 className="type-headingM">{ask[name].heading}</h3>
      <p className="home-body">{ask[name].body}</p>
    </div>
  )
}

function Ask() {
  return (
    <section id="ask" className="site-section">
      <div className="site-wrap">
        <h2 className="type-displayM">{ask.heading}</h2>
        <div className="home-ask">
          <AskItem name="mix" />
          <div className="home-ask-side"><AskItem name="market" /><AskItem name="day" /></div>
        </div>
        <p className="home-body home-ask-end">{ask.closing}</p>
      </div>
    </section>
  )
}

function Method() {
  return (
    <section id="method" className="site-section">
      <div className="site-wrap home-method">
        <h2 className="type-displayM">{method.heading}</h2>
        <div>
          <p className="home-statement">{method.lead}</p>
          <p className="home-body">{method.body}</p>
          <p className="home-body"><LandingLink link={method.link} className="home-link" /></p>
        </div>
      </div>
    </section>
  )
}

function Why() {
  return (
    <section id="why" className="site-section">
      <div className="site-wrap home-why">
        <picture>
          <source type="image/avif" srcSet={`${avifSmall} 360w, ${avifLarge} 720w`} sizes="360px" />
          <img src={photoSmall} srcSet={`${photoSmall} 360w, ${photoLarge} 720w`} sizes="360px" width="360" height="450" loading="lazy" decoding="async" alt={why.name} />
        </picture>
        <div>
          <h2 className="type-displayQ">{why.heading}</h2>
          {why.body.map(p => <p key={p} className="home-body">{p}</p>)}
          <p className="home-name">{why.name}</p>
          <p className="home-role">{why.role} <a className="home-link-plain" href={why.link.href} target="_blank" rel="noopener">{why.link.label}</a></p>
        </div>
      </div>
    </section>
  )
}

function Questions() {
  return (
    <section id="questions" className="site-section">
      <div className="site-wrap home-questions">
        <h2 className="type-displayM">{questions.heading}</h2>
        <div>
          {questions.items.map((q, i) => (
            <details key={q.question} open={i === 0}>
              <summary className="type-headingS">{q.question}</summary>
              <p className="home-body">{q.answer}</p>
            </details>
          ))}
        </div>
      </div>
    </section>
  )
}

export default function Landing() {
  const [value, setValue] = useState(hero.tickers)
  const [error, setError] = useState(null)
  const inputRef = useRef(null)
  const navigate = useNavigate()
  useWindowScroll()

  // Both "See my risk" buttons send what is in the hero's input. If it can't be
  // read, the message and the focus go there.
  const submit = event => {
    event.preventDefault()
    const { tickers, error: problem } = parseTickers(value)
    setError(problem)
    if (problem) return inputRef.current.focus()
    const url = appLink(APP_URL, tickers)
    if (url.startsWith('/')) navigate(url)
    else window.location.assign(url)
  }

  return (
    <div className="site site--solid home">
      <Nav nav={nav} navAction={navAction} />
      <Hero value={value} onChange={v => { setValue(v); setError(null) }} onSubmit={submit} error={error} inputRef={inputRef} />
      <main>
        <What />
        <NextYear />
        <Crashes />
        <Tour />
        <Ask />
        <Method />
        <Why />
        <Questions />
        <section className="home-closing">
          <h2 className="type-displayL">{closing.heading}</h2>
          <form onSubmit={submit}><button type="submit" className="btn-primary home-go">{hero.action}</button></form>
        </section>
      </main>
      <Footer />
    </div>
  )
}
