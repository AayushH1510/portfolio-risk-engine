// Generates src/landing-theme.css from design/tokens.json: the landing pages'
// layout values as custom properties and their editorial type scale as
// .type-<role> classes. Runs in prebuild and predev, so the two never drift.
// Colours, fonts and radii are the app's (src/index.css).
import tokens from '../design/tokens.json' with { type: 'json' }

const entries = node => Object.entries(node).filter(([k]) => !k.startsWith('$'))

const layout = entries(tokens.layout).map(([k, v]) => `  --layout-${k}: ${v};`)
const type = entries(tokens.type).map(([role, t]) => [
  `.type-${role} {`,
  `  font-family: var(--font-${t.font});`,
  `  font-size: ${t.size};`,
  `  font-weight: ${t.weight};`,
  `  line-height: ${t.leading};`,
  t.tracking && `  letter-spacing: ${t.tracking};`,
  '}',
].filter(Boolean).join('\n'))

console.log(`/* GENERATED FILE: do not edit by hand.
   Source: design/tokens.json via scripts/tokens-to-css.mjs (runs in prebuild/predev). */
:root {
${layout.join('\n')}
}

${type.join('\n')}`)
