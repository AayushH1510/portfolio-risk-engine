import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { about, legalMeta } from './src/content/landing'
import { meta as methodology } from './src/content/methodology'
import { withMeta } from './src/lib/pageMeta'

// /about, /methodology, /privacy and /terms are the same app, but link previews read the HTML
// without running it. So the build writes about.html and so on, index.html with that page's
// own title and share text, and vercel.json serves them.
function ownMetaPages() {
  return {
    name: 'own-meta-pages',
    enforce: 'post',
    generateBundle(_, bundle) {
      for (const [name, meta] of Object.entries({ about: about.meta, methodology, ...legalMeta })) {
        this.emitFile({ type: 'asset', fileName: `${name}.html`, source: withMeta(bundle['index.html'].source, meta) })
      }
    },
  }
}

export default defineConfig({
  plugins: [react(), ownMetaPages()],
  server: {
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
})