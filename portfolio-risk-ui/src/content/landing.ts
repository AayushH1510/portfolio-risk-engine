/**
 * landing.ts: the landing page as data.
 *
 * THE RULE: no copy, no metric, no price, and no section ordering lives inside
 * a component. Components render a typed block; this file (or a CMS payload
 * shaped like it) decides what blocks exist and in what order.
 *
 * Adding a section later = add a variant to `Block`, add one entry to the
 * renderer registry, append to `landingPage.blocks`. No existing file changes.
 *
 * If you move this to a CMS (Contentlayer, Sanity, Payload, MDX frontmatter),
 * keep these types as the contract and validate the payload against them,
 * e.g. mirror them as a zod schema and parse at the fetch boundary.
 */

import { APP_VERSION } from '../lib/version.js';

/* ------------------------------------------------------------------ atoms */

export interface Link {
  label: string;
  href: string;
  /** The app's buttons: 'primary' = mint fill, 'secondary' = outlined, 'quiet' = text only */
  variant?: 'primary' | 'secondary' | 'quiet';
}

/* ----------------------------------------------------------------- blocks */

export interface HeroBlock {
  type: 'hero';
  eyebrow: string[];
  /** Segments are concatenated; `emphasis: true` renders display-italic. */
  headline: Array<{ text: string; emphasis?: boolean; break?: boolean }>;
  lead: string;
  actions: Link[];
  reassurance?: string;
  /** Dashboard metric keys (lib/dashboard.js); the values are the sample data's. */
  metrics: string[];
}

export interface ProductPlateBlock {
  type: 'productPlate';
  /** The app's tab names; the first one is shown open. */
  tabs: string[];
}

export interface StatsBandBlock {
  type: 'statsBand';
  stats: Array<{ figure: string; caption: string }>;
}

export interface ProseBlock {
  type: 'prose';
  index: string;
  label: string;
  heading: string;
  paragraphs: string[];
  moreLink?: Link;
}

export interface CardsBlock {
  type: 'cards';
  index: string;
  label: string;
  heading: string;
  cards: Array<{ ordinal: string; title: string; body: string }>;
}

export interface StepsBlock {
  type: 'steps';
  index: string;
  label: string;
  heading: string;
  steps: Array<{
    ordinal: string;
    title: string;
    body: string;
    /** Side-panel. Lines are rendered verbatim. */
    annotation: string[];
  }>;
}

export interface FeaturesBlock {
  type: 'features';
  index: string;
  label: string;
  features: Array<{
    kicker: string;
    heading: string;
    body: string;
    tags?: string[];
    /** Which visual to pair with the copy. Registry key, not a file path. */
    visual: 'distribution' | 'simulation' | 'stress' | 'frontier';
    /** Side the visual sits on at desktop widths. */
    visualSide: 'left' | 'right';
  }>;
}

export interface PillarsBlock {
  type: 'pillars';
  index: string;
  label: string;
  heading: string;
  pillars: Array<{ title: string; body: string }>;
  /** Optional continuation link below the pillar grid, e.g. the full
   *  technical methodology page. A natural "keep reading" for this section,
   *  not a nav item. */
  moreLink?: Link;
}

export interface PricingBlock {
  type: 'pricing';
  index: string;
  label: string;
  heading: string;
  /** One centred message while the product is free. */
  lead: string;
  action: Link;
  note?: string;
}

export interface FaqBlock {
  type: 'faq';
  index: string;
  label: string;
  items: Array<{ question: string; answer: string }>;
}

export interface CtaBlock {
  type: 'cta';
  heading: string;
  lead: string;
  actions: Link[];
}

export type Block =
  | HeroBlock
  | ProductPlateBlock
  | StatsBandBlock
  | ProseBlock
  | CardsBlock
  | StepsBlock
  | FeaturesBlock
  | PillarsBlock
  | PricingBlock
  | FaqBlock
  | CtaBlock;

export interface LandingPage {
  brand: { name: string; version: string; appUrl: string };
  nav: Link[];
  navAction: Link;
  /** Anchor ids are derived from this list, so nav links stay in sync. */
  blocks: Array<Block & { id?: string }>;
  footer: {
    disclaimer: string;
    columns: Array<{ heading: string; links: Link[] }>;
    copyright: string;
    tagline: string;
  };
  /** 0–100. Global parallax damper, exposed so it can be tuned without a deploy. */
  motionIntensity: number;
}

/* ------------------------------------------------------------- the payload */

// Vite: only VITE_-prefixed vars reach the client. Add VITE_APP_URL to .env.example.
const APP_URL = import.meta.env?.VITE_APP_URL ?? '/app';

export const landingPage: LandingPage = {
  brand: { name: 'Varense', version: APP_VERSION, appUrl: APP_URL },

  nav: [
    { label: 'What', href: '#what' },
    { label: 'Why', href: '#why' },
    { label: 'How', href: '#how' },
    { label: 'Method', href: '#method' },
    { label: 'Pricing', href: '#pricing' },
  ],
  navAction: { label: 'Launch the app →', href: APP_URL, variant: 'secondary' },

  motionIntensity: 35,

  blocks: [
    {
      id: 'top',
      type: 'hero',
      eyebrow: ['Portfolio risk engine', APP_VERSION],
      headline: [
        { text: 'Know how your portfolio behaves' },
        { text: 'before', emphasis: true, break: true },
        { text: ' the market tells you.' },
      ],
      lead: 'Varense runs correlated Monte Carlo, historical crisis replay, and the full set of standard risk measures across your holdings - the kind of arithmetic an institutional desk runs on a book of billions, applied to a portfolio of up to five tickers.',
      actions: [
        { label: 'Launch the app', href: APP_URL, variant: 'primary' },
        { label: 'Read the methodology', href: '#method', variant: 'secondary' },
      ],
      reassurance: 'No account. No brokerage link.',
      metrics: ['var_95', 'cvar_95', 'sharpe_ratio', 'max_drawdown', 'average_correlation'],
    },

    {
      type: 'productPlate',
      tabs: ['Dashboard', 'Risk Analysis', 'Monte Carlo', 'Efficient Frontier', 'Valuation', 'Compare', 'Backtest', 'Learn'],
    },

    {
      type: 'statsBand',
      stats: [
        { figure: '1,000', caption: 'simulated futures per run' },
        { figure: '3', caption: 'historical crises replayed' },
        { figure: '4', caption: 'risk-adjusted ratios' },
        { figure: '252', caption: 'trading days in each simulated year' },
      ],
    },

    {
      id: 'what',
      type: 'prose',
      index: '01',
      label: 'What it is',
      heading: 'A risk engine. Not a stock picker.',
      paragraphs: [
        'Varense takes the portfolio you already hold and answers a single question in a dozen ways: **what can this lose, and how often?**',
        'Enter your tickers and weights. The engine pulls real price history, builds the covariance structure between your holdings, and runs the full risk stack: value at risk, tail expectation, correlated Monte Carlo, crisis replay, a simulated efficient frontier. No recommendations. No signals. Just the distribution you are actually exposed to.',
      ],
      moreLink: { label: 'See the full product overview →', href: '/overview', variant: 'quiet' },
    },

    {
      id: 'why',
      type: 'cards',
      index: '02',
      label: 'Why it matters',
      heading: 'Every tool shows you the return. Almost none show you the risk you took to get it.',
      cards: [
        {
          ordinal: '01',
          title: 'Returns are the part you can see',
          body: 'A green line tells you what happened once. It says nothing about the ninety-nine other years that could have happened instead - including the ones that would have taken you out.',
        },
        {
          ordinal: '02',
          title: 'Correlation is a hidden position',
          body: "Three excellent companies in one sector can be one position wearing three names. Diversification you can't measure is diversification you don't have.",
        },
        {
          ordinal: '03',
          title: 'The tail is where accounts end',
          body: 'Average outcomes are comfortable and useless. What matters is the worst 5% - its depth, its duration, and whether you could sit through it.',
        },
      ],
    },

    {
      id: 'how',
      type: 'steps',
      index: '03',
      label: 'How it works',
      heading: 'Three inputs. One click. Every number.',
      steps: [
        {
          ordinal: '01',
          title: 'Describe the book',
          body: 'Up to five tickers, a portfolio value, and weights by percentage or dollar amount. Nothing to connect, nothing to upload.',
          annotation: ['AAPL  34%', 'MSFT  33%', 'GOOGL 33%', '100% allocated'],
        },
        {
          ordinal: '02',
          title: 'Run the engine',
          body: 'Varense loads price history, estimates the covariance matrix, and factors it with a Cholesky decomposition so simulated paths move together the way your holdings actually have.',
          annotation: ['Σ → LLᵀ', '1,000 paths', '252 trading days', 'bear · base · bull'],
        },
        {
          ordinal: '03',
          title: 'Read the verdict',
          body: 'Seven views of the same portfolio - dashboard, risk, simulation, frontier, valuation, comparison, backtest - with a plain-language reading beside the numbers. Export to PDF or CSV.',
          annotation: ['VaR · CVaR · β · α', 'Sharpe · Sortino', 'Treynor · Info ratio', 'PDF / CSV export'],
        },
      ],
    },

    {
      id: 'features',
      type: 'features',
      index: '04',
      label: 'The engine',
      features: [
        {
          kicker: 'Value at risk · CVaR',
          heading: 'The size of a bad day, and the size of a worse one.',
          body: 'VaR at 95% and 99% marks the loss threshold you should expect to breach one day in twenty and one in a hundred. CVaR answers the question VaR refuses to: when you do breach it, how far past it do you go?',
          tags: ['95% & 99% confidence', 'From historical returns'],
          visual: 'distribution',
          visualSide: 'right',
        },
        {
          kicker: 'Monte Carlo · Cholesky-correlated',
          heading: 'A thousand versions of next year.',
          body: 'Uncorrelated simulation is a lie that flatters your portfolio. Varense factors the covariance matrix so every simulated path preserves the historical relationships between your holdings, then runs the year a thousand times under each of three drifts: bear, base, and bull.',
          tags: ['Chance of profit', 'Chance of −10%', 'Percentile bands'],
          visual: 'simulation',
          visualSide: 'left',
        },
        {
          kicker: 'Historical stress testing',
          heading: 'Crises you have already lived through, replayed against what you hold now.',
          body: "Simulation assumes tomorrow resembles the distribution. History doesn't. Varense replays 2008, the COVID crash, and the 2022 drawdown across your current book to show the loss you would have carried, and how long it took to come back.",
          visual: 'stress',
          visualSide: 'right',
        },
        {
          kicker: 'Efficient frontier · Backtest',
          heading: 'Where you sit, and where you could have sat.',
          body: 'The frontier plots 5,000 simulated mixes of your holdings and marks the one with the best return per unit of risk. Then the backtest settles the argument: your allocation against equal-weight and against a benchmark of your choosing, S&P 500, Nasdaq 100, gold, international markets, and more, over the same window, with the return, volatility, Sharpe ratio, and drawdown of each.',
          tags: ['5,000 simulated mixes', 'Equal-weight comparison', 'Eight benchmarks'],
          visual: 'frontier',
          visualSide: 'left',
        },
      ],
    },

    {
      id: 'method',
      type: 'pillars',
      index: '05',
      label: 'Method & trust',
      heading: 'Nothing hidden, because nothing needs to be.',
      pillars: [
        {
          title: 'No brokerage connection',
          body: "Varense never asks for brokerage credentials or access to your holdings. You type tickers and weights; nothing else is needed to run an analysis.",
        },
        {
          title: 'Published math',
          body: 'Every metric starts from a standard textbook definition - historical VaR and CVaR, Cholesky-correlated Monte Carlo, Markowitz-style frontier simulation. The formulas are documented, not proprietary, down to the exact constants, and where ours differ from the textbook the methodology says so.',
        },
        {
          title: 'Real market data',
          body: 'Historical prices come from Twelve Data; real-time quotes and fundamentals come from Finnhub. Prices and fundamentals are kept for up to 24 hours before they are fetched again, quotes for up to a minute. No synthetic prices.',
        },
        {
          title: 'Educational, by design',
          body: 'Varense is an analysis tool, not an advisor. It produces no recommendations, holds no assets, and takes no position on what you should do next.',
        },
      ],
      moreLink: { label: 'Read the full methodology →', href: '/methodology', variant: 'quiet' },
    },

    {
      id: 'pricing',
      type: 'pricing',
      index: '06',
      label: 'Pricing',
      heading: 'Free while we’re in beta.',
      lead: 'Every early user gets full access to the entire engine - Monte Carlo, stress testing, the efficient frontier, backtesting, all of it - at no cost. Paid plans will follow once the beta ends, but nothing you run today will be billed retroactively.',
      action: { label: 'Start using Varense', href: APP_URL, variant: 'primary' },
      note: 'Free during the beta. Pricing to be announced.',
    },

    {
      id: 'faq',
      type: 'faq',
      index: '07',
      label: 'Questions',
      items: [
        {
          question: 'Is this financial advice?',
          answer: 'No. Varense is an educational analysis tool. It computes standard risk statistics on a portfolio you describe and never recommends buying, selling, or holding anything. Past performance does not guarantee future results.',
        },
        {
          question: 'Do I have to connect my brokerage account?',
          answer: 'Never. You enter tickers and weights by hand. Varense holds no brokerage credentials, no account links, and no record of what you own unless you choose to save a portfolio.',
        },
        {
          question: 'Why is there a limit on how many tickers I can add?',
          answer: 'Correlated simulation cost grows with the square of the position count, and market data is metered per symbol, so the engine currently caps a portfolio at five tickers (it works best with three). That limit applies to everyone during the beta - there is no paid tier to unlock more today.',
        },
        {
          question: 'How accurate is a Monte Carlo projection?',
          answer: 'It is a model, and every model is wrong in a specific way. Drawing daily returns from a normal distribution understates fat tails, and it assumes correlations hold. That is precisely why Varense pairs it with historical crisis replay - the two disagree, and the disagreement is informative.',
        },
        {
          question: 'Where does the market data come from?',
          answer: 'Two sources, split by purpose. Finnhub provides real-time quotes and company fundamentals, powering the stock detail view and the valuation screen. Twelve Data provides the historical price series behind portfolio analysis, backtesting, and Monte Carlo simulation. Prices and fundamentals are kept for up to 24 hours before they are fetched again, quotes for up to a minute. You choose the window: one month to five years, the last ten years, or your own dates.',
        },
      ],
    },

    {
      type: 'cta',
      heading: 'Run your portfolio through it.',
      lead: 'Up to five tickers, one click, and a distribution you can actually look at.',
      actions: [
        { label: 'Launch the app', href: APP_URL, variant: 'primary' },
        { label: 'See what it computes', href: '#features', variant: 'secondary' },
      ],
    },
  ],

  footer: {
    disclaimer:
      'Varense is an educational tool. It is not financial advice, and past performance does not guarantee future results.',
    columns: [
      {
        heading: 'Product',
        links: [
          { label: 'What it is', href: '#what' },
          { label: 'The engine', href: '#features' },
          { label: 'Pricing', href: '#pricing' },
          { label: 'Product overview', href: '/overview' },
        ],
      },
      {
        heading: 'Method',
        links: [
          { label: 'Methodology', href: '#method' },
          { label: 'FAQ', href: '#faq' },
          { label: 'Learn', href: APP_URL },
        ],
      },
      {
        heading: 'Legal',
        links: [
          { label: 'Privacy', href: '/privacy' },
          { label: 'Terms', href: '/terms' },
          { label: 'Disclosures', href: '/terms' },
        ],
      },
    ],
    copyright: `© ${new Date().getFullYear()} Varense`,
    tagline: 'Built for people who read the footnotes.',
  },
};
