import Logo from '../Logo'
import LandingLink from './LandingLink'

// Off the landing page its #anchors have to lead back to it: pass home="/".
export default function Footer({ brand, footer, home = '' }) {
  return (
    <footer className="site-footer">
      <div className="site-wrap site-footer-main">
        <div className="site-footer-about">
          <div className="site-brand"><Logo variant="horizontal" size={26} /><span className="label">{brand.version}</span></div>
          <p>{footer.disclaimer}</p>
        </div>
        <div className="site-footer-columns">
          {footer.columns.map(col => (
            <div key={col.heading}>
              <span className="label">{col.heading}</span>
              {col.links.map(link => (
                <LandingLink key={link.label} className="" link={link.href.startsWith('#') ? { ...link, href: home + link.href } : link} />
              ))}
            </div>
          ))}
        </div>
      </div>
      <div className="site-wrap site-footer-end">
        <span>{footer.copyright}</span>
        <span>{footer.tagline}</span>
      </div>
    </footer>
  )
}
