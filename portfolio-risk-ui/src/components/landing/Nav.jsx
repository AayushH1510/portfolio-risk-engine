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

export default function Nav({ nav, navAction }) {
  const [scrolled, setScrolled] = useState(false)
  const [menuOpen, setMenuOpen] = useState(false)

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 24)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  return (
    <nav className="site-nav" data-over="hero" data-scrolled={scrolled || undefined} aria-label="Main">
      <div className="site-wrap site-nav-row">
        <a href="#top" className="site-brand"><Logo variant="horizontal" size={36} /></a>
        <div className="site-nav-links">
          {nav.map(link => <LandingLink key={link.href} link={link} className="page-link" />)}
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
      <MobileMenu open={menuOpen} onClose={() => setMenuOpen(false)} nav={nav} />
    </nav>
  )
}

// The nav of a page that isn't the landing page (/methodology).
export function PageNav({ title, back, action }) {
  return (
    <nav className="site-nav" data-over="page" data-scrolled="" aria-label="Main">
      <div className="site-wrap site-nav-row">
        <Link to="/" className="site-brand">
          <Logo variant="horizontal" size={36} />
          <span className="label method-back">{title}</span>
        </Link>
        <div className="page-nav" style={{ flexWrap: 'nowrap' }}>
          <LandingLink link={back} className="page-link method-back" />
          <LandingLink link={action} className="btn-outline btn-md" />
        </div>
      </div>
    </nav>
  )
}
