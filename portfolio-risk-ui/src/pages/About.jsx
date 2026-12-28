import { Link } from 'react-router-dom'
import { about, hero, nav, navAction } from '../content/landing'
import Footer from '../components/landing/Footer'
import Nav from '../components/landing/Nav'
import { usePageMeta } from '../hooks/usePageMeta'
import { useWindowScroll } from '../hooks/useWindowScroll'
import photoSmall from '../assets/founder/founder-360.webp'
import photoLarge from '../assets/founder/founder-720.webp'
import avifSmall from '../assets/founder/founder-360.avif'
import avifLarge from '../assets/founder/founder-720.avif'

export default function About() {
  useWindowScroll()
  usePageMeta(about.meta)

  return (
    <div className="site home about">
      <Nav nav={nav} navAction={navAction} home="/" />
      <main>
        <div className="site-wrap">
          <h1 className="type-displayQ">{about.heading}</h1>
          <div className="about-body">
            <picture>
              <source type="image/avif" srcSet={`${avifSmall} 360w, ${avifLarge} 720w`} sizes="360px" />
              <img src={photoSmall} srcSet={`${photoSmall} 360w, ${photoLarge} 720w`} sizes="360px" width="360" height="450" decoding="async" alt={about.name} />
            </picture>
            <div>
              {about.body.map(p => <p key={p} className="home-body">{p}</p>)}
              <p className="about-name">{about.name}</p>
              <p className="about-role">{about.role} <a className="home-link-plain" href={about.link.href} target="_blank" rel="noopener">{about.link.label}</a></p>
              <Link to="/#start" className="btn-primary home-go">{hero.action}</Link>
            </div>
          </div>
        </div>
      </main>
      <Footer />
    </div>
  )
}
