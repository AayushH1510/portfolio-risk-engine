import { useEffect } from 'react'
import { siteMeta } from '../content/landing'

const apply = ({ title, description }) => {
  document.title = title
  document.querySelector('meta[name="description"]').content = description
}

// The tab title and description while a page is open, for visits that come through the
// router. A direct visit has them already, from the page's own HTML file, so leaving
// has to put the site's own back rather than what was there before.
export function usePageMeta(meta) {
  useEffect(() => {
    apply(meta)
    return () => apply(siteMeta)
  }, [meta])
}
