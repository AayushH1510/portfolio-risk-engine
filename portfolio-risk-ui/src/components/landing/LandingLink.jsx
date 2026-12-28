import { Link } from 'react-router-dom'

const VARIANTS = {
  primary: 'btn-primary btn-lg',
  secondary: 'btn-outline btn-lg',
  quiet: 'btn-text site-more-link',
}

// Every link that comes from content/landing.ts. Paths inside the app go through
// the router; #anchors, other sites and /overview (a static page) are plain links.
// `variant` picks one of the app's buttons.
export default function LandingLink({ link, className, ...rest }) {
  const props = { className: className ?? VARIANTS[link.variant], ...(link.newTab && { target: '_blank', rel: 'noopener' }), ...rest }
  return link.href.startsWith('/') && link.href !== '/overview'
    ? <Link to={link.href} {...props}>{link.label}</Link>
    : <a href={link.href} {...props}>{link.label}</a>
}
