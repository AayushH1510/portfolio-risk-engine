import Hero from './Hero'
import ProductPlate from './ProductPlate'
import StatsBand from './StatsBand'
import Prose from './Prose'
import Cards from './Cards'
import Steps from './Steps'
import Features from './Features'
import Pillars from './Pillars'
import Pricing from './Pricing'
import Faq from './Faq'
import Cta from './Cta'

// Landing.jsx checks every block in the content against this map, and throws in
// development when a renderer is missing.
export const BLOCK_RENDERERS = {
  hero: Hero,
  productPlate: ProductPlate,
  statsBand: StatsBand,
  prose: Prose,
  cards: Cards,
  steps: Steps,
  features: Features,
  pillars: Pillars,
  pricing: Pricing,
  faq: Faq,
  cta: Cta,
}
