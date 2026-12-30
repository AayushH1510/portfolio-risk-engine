// A page's own title, description and share text, written over the homepage's in
// index.html. vite.config.js uses it to build about.html, methodology.html,
// privacy.html and terms.html: whatever makes a link preview reads the file, not the running app.
const escape = text => text.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;')

export function withMeta(html, { url, title, description, share }) {
  const put = (text, pattern, value) => {
    if (!pattern.test(text)) throw new Error(`withMeta: nothing matches ${pattern}`)
    return text.replace(pattern, (_, before, after) => before + escape(value) + after)
  }
  const tags = {
    description, 'og:url': url, 'og:title': share, 'og:description': description,
    'twitter:title': share, 'twitter:description': description,
  }
  return Object.entries(tags).reduce(
    (text, [name, value]) => put(text, new RegExp(`((?:name|property)="${name}" content=")[^"]*(")`), value),
    put(html, /(<title>)[^<]*(<\/title>)/, title),
  )
}
