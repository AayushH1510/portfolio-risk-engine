import { brand, footer } from '../../content/landing'
import Logo from '../Logo'
import LandingLink from './LandingLink'

// The footer of every site page. Its section links lead to / from anywhere.
export default function Footer() {
  return (
    <footer className="site-footer">
      <div className="site-wrap">
        <div className="site-footer-main">
          <div className="site-footer-about">
            <div className="site-brand"><Logo variant="horizontal" size={26} /><span className="label">{brand.version}</span></div>
            <p>{footer.disclaimer}</p>
          </div>
          <div className="site-footer-columns">
            {footer.columns.map(col => (
              <div key={col.heading}>
                <span className="label">{col.heading}</span>
                {col.links.map(link => <LandingLink key={link.label} link={link} className="" />)}
              </div>
            ))}
          </div>
        </div>
        <div className="site-footer-end">
          <span>{footer.copyright}</span>
          <span>{footer.tagline}</span>
        </div>
      </div>
    </footer>
  )
}
