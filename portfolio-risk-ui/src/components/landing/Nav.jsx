import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import Logo from '../Logo'
import { CloseIcon, MenuIcon } from '../Icons'
import useOverlay from '../../hooks/useOverlay'
import LandingLink from './LandingLink'

// The menu below 768px. useOverlay locks scrolling, traps Tab and closes on Escape.
function MobileMenu({ open, onClose, nav }) {
  const panelRef = useRef(null)
  useOverlay(open, panelRef, onClose)
  if (!open) return null
  return (
    <>
      <div className="site-menu-scrim" onClick={onClose} />
      <div id="nav-mobile-menu" ref={panelRef} className="site-menu">
        {nav.map(link => <LandingLink key={link.href} link={link} className="" onClick={onClose} />)}
      </div>
    </>
  )
}

// How far down the page you are. It sets the line's width directly, with no re-render, and
// tells the bar when the page has moved (see --nav-tint).
function ScrollProgress() {
  const ref = useRef(null)
  useEffect(() => {
    const update = () => {
      const room = document.documentElement.scrollHeight - window.innerHeight
      ref.current.style.transform = `scaleX(${room > 0 ? Math.min(1, window.scrollY / room) : 0})`
      ref.current.closest('.site-nav').toggleAttribute('data-scrolled', window.scrollY > 40)
    }
    update()
    // The page grows as its charts load, so watch its height as well.
    const grows = new ResizeObserver(update)
    grows.observe(document.body)
    window.addEventListener('scroll', update, { passive: true })
    window.addEventListener('resize', update)
    return () => { grows.disconnect(); window.removeEventListener('scroll', update); window.removeEventListener('resize', update) }
  }, [])
  return <div className="site-progress" aria-hidden="true"><span ref={ref} /></div>
}

// The nav link of the section on screen.
export function useCurrentSection(nav, on, line = () => window.innerHeight * 0.4) {
  const [current, setCurrent] = useState(null)
  useEffect(() => {
    if (!on) return
    const update = () => {
      const passed = nav.filter(l => document.querySelector(l.href)?.getBoundingClientRect().top <= line())
      setCurrent(passed.at(-1)?.href ?? null)
    }
    update()
    window.addEventListener('scroll', update, { passive: true })
    return () => window.removeEventListener('scroll', update)
  }, [nav, on])
  return current
}

// On another page the section links have to lead back to /: pass home="/".
export default function Nav({ nav, navAction, home = '' }) {
  const links = nav.map(link => ({ ...link, href: home + link.href }))
  const [menuOpen, setMenuOpen] = useState(false)

  const current = useCurrentSection(nav, !home)

  return (
    <nav className="site-nav" data-over={home ? 'page' : 'hero'} aria-label="Main">
      <ScrollProgress />
      <div className="site-wrap site-nav-row">
        {home
          ? <Link to={home} className="site-brand"><Logo variant="horizontal" size={36} /></Link>
          : <a href="#top" className="site-brand"><Logo variant="horizontal" size={36} /></a>}
        <div className="site-nav-links">
          {links.map(link => <LandingLink key={link.href} link={link} className="page-link" aria-current={link.href === current ? 'true' : undefined} />)}
        </div>
        <div className="site-nav-end">
          <LandingLink link={navAction} className="page-link site-nav-app" />
          <button
            type="button"
            className="site-nav-toggle"
            onClick={() => setMenuOpen(o => !o)}
            aria-expanded={menuOpen}
            aria-controls="nav-mobile-menu"
            aria-label={menuOpen ? 'Close menu' : 'Open menu'}
          >
            {menuOpen ? <CloseIcon size={16} /> : <MenuIcon size={16} />}
          </button>
        </div>
      </div>
      <MobileMenu open={menuOpen} onClose={() => setMenuOpen(false)} nav={links} />
    </nav>
  )
}

// The nav of a page that isn't the landing page (/methodology).
export function PageNav({ title, back, action }) {
  return (
    <nav className="site-nav" data-over="page" aria-label="Main">
      <ScrollProgress />
      <div className="site-wrap site-nav-row">
        <Link to="/" className="site-brand">
          <Logo variant="horizontal" size={36} />
          <span className="label method-back">{title}</span>
        </Link>
        <div className="site-nav-end">
          <LandingLink link={back} className="page-link method-back" />
          <LandingLink link={action} className="page-link site-nav-app" />
        </div>
      </div>
    </nav>
  )
}
