import { useState } from 'react'
import Segmented from '../components/Segmented'
import { learnContent } from '../content/learnContent'
import { splitFigures } from '../lib/figures'

const TIERS = [
  { key: 'baby',       label: 'Beginner Investor' },
  { key: 'individual', label: 'Retail Investor' },
  { key: 'expert',     label: 'Expert Investor' },
]

const SECTIONS = [
  {
    category: 'Return & risk basics',
    items: [
      { key: 'annual_return', label: 'Annual Return' },
      { key: 'volatility',    label: 'Volatility' },
      { key: 'max_drawdown',  label: 'Max Drawdown' },
    ],
  },
  {
    category: 'Risk-adjusted performance',
    items: [
      { key: 'sharpe_ratio',       label: 'Sharpe Ratio' },
      { key: 'sortino_ratio',      label: 'Sortino Ratio' },
      { key: 'treynor_ratio',      label: 'Treynor Ratio' },
      { key: 'information_ratio',  label: 'Information Ratio' },
    ],
  },
  {
    category: 'Downside risk',
    items: [
      { key: 'var_95',  label: 'VaR 95%' },
      { key: 'cvar_95', label: 'CVaR 95%' },
      { key: 'var_99',  label: 'VaR 99%' },
      { key: 'cvar_99', label: 'CVaR 99%' },
    ],
  },
  {
    category: 'Market comparison',
    items: [
      { key: 'beta',  label: 'Beta' },
      { key: 'alpha', label: 'Alpha' },
    ],
  },
  {
    category: 'Diversification',
    items: [
      { key: 'diversification_score', label: 'Diversification Score' },
      { key: 'correlation_matrix',    label: 'Correlation Matrix' },
      { key: 'sector_exposure',       label: 'Sector Exposure' },
    ],
  },
  {
    category: 'Advanced analysis',
    items: [
      { key: 'rolling_metrics',    label: 'Rolling Volatility & Sharpe' },
      { key: 'monte_carlo',        label: 'Monte Carlo Simulation' },
      { key: 'scenario_analysis',  label: 'Bear / Base / Bull Scenarios' },
      { key: 'efficient_frontier', label: 'Efficient Frontier' },
      { key: 'stress_testing',     label: 'Historical Stress Testing' },
      { key: 'backtesting',        label: 'Backtesting' },
    ],
  },
]

// Prose with its figures and formulas in the number font.
function Prose({ text }) {
  return splitFigures(text).map((p, i) => (p.type === 'text'
    ? p.text
    : <span key={i} className={p.type === 'formula' ? 'prose-formula' : 'num prose-figure'}>{p.text}</span>))
}

export default function Learn() {
  const [tier, setTier] = useState('individual')

  return (
    <div className="learn">
      {/* Outside the scrolling part, so the level can be changed from anywhere. */}
      <div className="learn-levels">
        <Segmented label="Level" options={TIERS.map(t => ({ value: t.key, label: t.label }))} value={tier} onChange={setTier} />
      </div>

      <div className="learn-scroll tab-scroll-root">
        <p className="learn-intro">
          Every concept used in this tool, explained at three levels. Pick the one that matches how
          deep you want to go, you can switch anytime.
        </p>

        {SECTIONS.map((section, i) => (
          <section key={section.category} className="card learn-section rise" style={{ '--i': i }} aria-label={section.category}>
            <h2 className="heading">{section.category}</h2>
            {section.items.map(item => {
              const content = learnContent[item.key]
              if (!content) return null
              return (
                <article key={item.key} className="learn-item">
                  <h3><Prose text={item.label} /></h3>
                  <p><Prose text={content[tier]} /></p>
                </article>
              )
            })}
          </section>
        ))}

        <p className="learn-note">
          This tool is for educational purposes only and does not constitute financial advice.
          Past performance does not guarantee future results.
        </p>
      </div>
    </div>
  )
}
