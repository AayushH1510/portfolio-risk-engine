import {
  LandingPage, LandingHeader, LandingHero, LandingFeatureGrid, LandingHowItWorks,
} from '../components/LandingLayout'
import Footer from '../components/landing/Footer'

const FEATURES = [
  {
    title: 'Cholesky-decomposed Monte Carlo',
    body: '1,000 correlated simulation paths, not naive univariate sampling.',
  },
  {
    title: 'Dual-confidence VaR/CVaR',
    body: 'VaR and expected shortfall at 95% and 99%, computed directly from the realized return distribution.',
  },
  {
    title: 'Historical stress testing',
    body: 'Worst peak-to-trough loss and recovery time in the 2008 GFC, COVID crash, and 2022 rate shock, leaving out any holding without prices for the whole window.',
  },
  {
    title: 'Treynor and Information ratio',
    body: 'Alongside Sharpe and Sortino, measured against the benchmark you choose.',
  },
  {
    title: 'Backtesting year by year',
    body: 'Your fixed weights against an equal split and your choice of benchmark, over the same window.',
  },
  {
    title: 'Simulated efficient frontier',
    body: '5,000 random mixes of your holdings, CAGR-consistent with realized returns.',
  },
]

const STEPS = [
  'Input tickers and weights',
  'Get the full risk analysis in one run',
  'Export for reporting',
]

export default function LandingPro() {
  return (
    <LandingPage>
      <LandingHeader crossLinkLabel="For individual investors →" crossLinkTo="/" />
      <LandingHero
        headline="Institutional-grade portfolio risk analytics, without the Bloomberg terminal price tag"
        subhead="Cholesky-correlated Monte Carlo, dual-confidence VaR/CVaR, a CAGR-consistent simulated efficient frontier, and real historical stress scenarios, for a portfolio of up to five tickers."
      />
      <LandingFeatureGrid features={FEATURES} />
      <LandingHowItWorks steps={STEPS} />
      <Footer />
    </LandingPage>
  )
}
