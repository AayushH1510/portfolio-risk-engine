import { footer } from '../../content/landing'
import LandingLink from './LandingLink'

export default function Footer() {
  return (
    <footer className="site-footer">
      <div className="site-wrap">
        <span>{footer.text}</span>
        <span className="site-footer-links">
          {footer.links.map(link => <LandingLink key={link.href} link={link} className="" />)}
        </span>
      </div>
    </footer>
  )
}
