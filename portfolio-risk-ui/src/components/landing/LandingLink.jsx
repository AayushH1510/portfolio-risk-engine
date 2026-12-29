import { Link } from 'react-router-dom'

// Every link that comes from content/landing.ts. Paths inside the app go through
// the router; #anchors, other sites and /overview (a static page) are plain links.
export default function LandingLink({ link, ...rest }) {
  const props = { ...(link.newTab && { target: '_blank', rel: 'noopener' }), ...rest }
  return link.href.startsWith('/') && link.href !== '/overview'
    ? <Link to={link.href} {...props}>{link.label}</Link>
    : <a href={link.href} {...props}>{link.label}</a>
}
