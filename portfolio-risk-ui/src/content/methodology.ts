/**
 * methodology.ts: the words and formulas on /methodology.
 *
 * Each measure gives, in this order: what it tells you, the formula, the recorded example
 * (content/sampleData.js, so a new recording updates the page), and `choice` where Varense
 * does something a textbook might not. `detail`, `code` and `where` open on a click.
 * Every statement is checked against stats_engine.py, api.py and price_store.py. When one of
 * those changes a calculation, change its entry here too.
 *
 * Formulas are lists of parts: a word or symbol, { frac: [top, bottom] }, { sqrt: [...] } or
 * { sup: [base, power] }. components/landing/Formula.jsx draws them.
 */
import { SAMPLE } from './sampleData.js';
import crashes from './home/crashes.json' with { type: 'json' };

export type Part = string | { frac: [Part[], Part[]] } | { sqrt: Part[] } | { sup: [Part[], Part[]] };

export interface Measure {
  id: string;
  name: string;
  /** One or two plain sentences: what it tells you. */
  plain: string;
  formula?: Part[];
  /** `figures` in backticks. */
  example?: string;
  choice?: string;
  detail?: string[];
  code?: string;
  /** Where it is in the app. */
  where?: string;
}

export const APP_URL: string = import.meta.env?.VITE_APP_URL ?? '/app';

const RISK_FREE = 0.045;
const d = SAMPLE.data;
const pct = (v: number) => `\`${v < 0 ? '−' : ''}${Math.abs(v * 100).toFixed(1)}%\``;
const num = (v: number) => `\`${v.toFixed(2)}\``;
const usd = (v: number) => `\`$${Math.abs(Math.round(v)).toLocaleString('en-US')}\``;
const total = SAMPLE.growth.at(-1)!.portfolio;
const excess = d.annualised_return - RISK_FREE;
const returnDays = d.period.n_days - 1;

/** The page's own title, description and share text. The build writes them into methodology.html. */
export const meta = {
  url: 'https://varense.vercel.app/methodology',
  title: 'How every number in Varense is worked out',
  share: 'How every number in Varense is worked out',
  description: 'The formula behind every measure in Varense, in plain words, with one worked example, the code, and the choices we made.',
};

export const intro = {
  heading: ['How every number', 'is worked out'],
  body: 'One example runs through this page: Apple, Microsoft and Google over the three years to December 2026, split almost evenly, starting with $10,000.',
};

export const groups: Array<{ id: string; title: string; items: Measure[] }> = [
  {
    id: 'return',
    title: 'Return for the risk',
    items: [
      {
        id: 'annualised-return',
        name: 'Annual return',
        plain: 'The steady yearly growth that would have taken you from the first value to the last.',
        formula: ['annual return', '=', { sup: [['(', { frac: [['end value'], ['start value']] }, ')'], [{ frac: [['252'], ['days']] }]] }, '−', '1'],
        example: `the portfolio grew ${pct(total)} in three years, which is ${pct(d.annualised_return)} a year.`,
        detail: [
          'This is the compound rate, also called CAGR. There are 252 trading days in a year, and “days” is how many there are in the period you pick.',
          'It assumes the split is brought back to your weights every day, with no trading costs or taxes. The efficient frontier uses the same method, so your own portfolio lines up with it.',
        ],
        code: 'cumulative = (1 + portfolio_returns).prod()\ncumulative ** (252 / n_days) - 1',
        where: 'Dashboard, Backtest and Compare. It is also the upright axis of the Efficient Frontier.',
      },
      {
        id: 'sharpe-ratio',
        name: 'Sharpe ratio',
        plain: 'How much return you got for each unit of ups and downs. Higher is better.',
        formula: ['Sharpe', '=', { frac: [['annual return', '−', 'risk-free rate'], ['volatility']] }],
        example: `(${pct(d.annualised_return)} − ${pct(RISK_FREE)}) ÷ ${pct(d.annualised_volatility)} = ${num(d.sharpe_ratio)}`,
        choice: 'we use the compound yearly return. Many textbooks use the simple average instead, which gives a slightly different figure.',
        detail: [
          'The risk-free rate is what you could earn without taking risk. We fix it at 4.5%. It does not follow the live Treasury rate.',
          'If a portfolio never moves at all, the ratio is shown as 0.',
        ],
        code: '(annual_return - 0.045) / (portfolio_returns.std() * sqrt(252))',
        where: 'Dashboard, Backtest and Compare, and for each mix on the Efficient Frontier.',
      },
      {
        id: 'sortino-ratio',
        name: 'Sortino ratio',
        plain: 'Like Sharpe, but it only counts the bad days. Swings upwards are not treated as risk.',
        formula: ['Sortino', '=', { frac: [['annual return', '−', 'risk-free rate'], ['downside volatility']] }],
        example: `(${pct(d.annualised_return)} − ${pct(RISK_FREE)}) ÷ ${pct(excess / d.sortino_ratio)} = ${num(d.sortino_ratio)}`,
        detail: [
          'Downside volatility looks at how far each day fell short of the risk-free rate. Days that beat it count as zero, but they still count as days. The shortfalls are squared, averaged, square-rooted and scaled to a year.',
          'As with Sharpe, the return on top is the compound one, and the risk-free rate is 4.5% a year.',
        ],
        code: 'shortfall = np.minimum(portfolio_returns - 0.045 / 252, 0)\ndownside = sqrt((shortfall ** 2).mean()) * sqrt(252)\n(annual_return - 0.045) / downside',
        where: 'Dashboard and Compare.',
      },
      {
        id: 'treynor-ratio',
        name: 'Treynor ratio',
        plain: 'The same idea as Sharpe, but it only counts the risk that comes from the market as a whole.',
        formula: ['Treynor', '=', { frac: [['annual return', '−', 'risk-free rate'], ['beta']] }],
        example: `(${pct(d.annualised_return)} − ${pct(RISK_FREE)}) ÷ ${num(d.beta_alpha.beta)} = ${num(excess / d.beta_alpha.beta)}`,
        detail: ['It is most useful when this portfolio is one part of a larger, spread-out one. If beta comes out as zero, it is shown as 0.'],
        code: '(annual_return - 0.045) / beta',
        where: 'Risk Analysis, when a benchmark is on.',
      },
      {
        id: 'information-ratio',
        name: 'Information ratio',
        plain: 'How steadily you beat the benchmark, not just by how much.',
        formula: ['ratio', '=', { frac: [['average daily gap'], ['spread of the gap']] }, '×', { sqrt: ['252'] }],
        detail: [
          'The gap is your return minus the benchmark’s, day by day. Its spread is the standard deviation.',
          'This one uses a simple average, not the compound return the three ratios above use. Grinold and Kahn use a simple average too, in Active Portfolio Management, but they take out the effect of beta first. We don’t.',
        ],
        code: 'gap = portfolio_returns - benchmark_returns\n(gap.mean() / gap.std()) * sqrt(252)',
        where: 'Risk Analysis, when a benchmark is on.',
      },
    ],
  },
  {
    id: 'risk',
    title: 'How bad it gets',
    items: [
      {
        id: 'annualised-volatility',
        name: 'Volatility',
        plain: 'How much the portfolio swings, up or down, scaled to a year.',
        formula: ['volatility', '=', 'spread of daily returns', '×', { sqrt: ['252'] }],
        example: `it is ${pct(d.annualised_volatility)} a year, or about ${pct(d.annualised_volatility / Math.sqrt(252))} on an ordinary day.`,
        detail: [
          '“Spread” is the standard deviation. The Dashboard works it out from how the stocks move together. The ratios measure the finished portfolio directly. Both give the same answer.',
          'Multiplying by √252 assumes one day has no effect on the next, which is only roughly true of real markets.',
        ],
        code: 'covariance = returns.cov() * 252\nsqrt(weights @ covariance @ weights)',
        where: 'Dashboard, Backtest and Compare. It is also the flat axis of the Efficient Frontier.',
      },
      {
        id: 'value-at-risk',
        name: 'Value at Risk (VaR)',
        plain: 'A bad day, in dollars. At 95%, you lose this much or more on about one day in 20.',
        example: `one day in 20 lost ${usd(d.var_cvar.var_dollar)} or more on a $10,000 portfolio.`,
        choice: 'we read it straight from days that really happened. We don’t assume that returns follow a bell curve.',
        detail: ['Line up every day in the period from worst to best and count 5% of the way in. That day’s loss is the 95% figure. For 99%, count 1% of the way in. When the count lands between two days, we take a point between their losses.'],
        code: 'np.percentile(portfolio_returns, 5)   # 95%\nnp.percentile(portfolio_returns, 1)   # 99%',
        where: 'Dashboard and Compare at 95%, Risk Analysis at both.',
      },
      {
        id: 'cvar-expected-shortfall',
        name: 'CVaR',
        plain: 'When a day is worse than that, how bad is it on average? Also called expected shortfall.',
        example: `the worst ${d.var_cvar.n_tail_days} of ${returnDays} days lost ${usd(d.var_cvar.cvar_dollar)} on average.`,
        detail: ['VaR tells you where the bad days begin, and nothing about how bad they get. CVaR is the average of every day at or beyond that point, so it is never the smaller loss.'],
        code: 'portfolio_returns[portfolio_returns <= var].mean()',
        where: 'Dashboard and Compare at 95%, Risk Analysis at both.',
      },
      {
        id: 'max-drawdown',
        name: 'Max drawdown',
        plain: 'The largest fall from a high point to the low that followed it.',
        formula: ['drawdown', '=', { frac: [['today', '−', 'highest so far'], ['highest so far']] }],
        example: `the portfolio was, at its worst, ${pct(Math.abs(d.max_drawdown))} below its own high.`,
        detail: ['It uses closing prices, so a deeper fall within a single day doesn’t show. The value you start with doesn’t count as a high: the first that can is the close one trading day later.'],
        code: 'wealth = (1 + portfolio_returns).cumprod()\nhigh = wealth.cummax()\n((wealth - high) / high).min()',
        where: 'Dashboard, Backtest and Compare.',
      },
      {
        id: 'stress-testing',
        name: 'Stress test',
        plain: 'Your exact split, put through three real crashes with the prices from those days.',
        example: `the falls were ${pct(-crashes.losses[0])} in 2008, ${pct(-crashes.losses[1])} in the COVID crash and ${pct(-crashes.losses[2])} in 2022.`,
        choice: 'a stock that wasn’t trading for the whole crash is left out, and the rest are scaled up to fill its place. The app names what was left out.',
        detail: [
          'The windows are October 2007 to March 2009, February to March 2020, and January to December 2022. Each figure is the worst fall from a high to a low inside its window.',
          'Weights are brought back to your split every day, with no trading costs. A fall that began before the window opens is only counted from its first day.',
          'Recovery is the number of trading days from the low until the portfolio first closes back at its earlier high. “Not yet” means it hasn’t.',
        ],
        code: '"2008 Financial Crisis"  2007-10-01 to 2009-03-31\n"COVID Crash"            2020-02-01 to 2020-03-31\n"2022 Rate Shock"        2022-01-01 to 2022-12-31',
        where: 'Risk Analysis.',
      },
      {
        id: 'rolling-metrics',
        name: 'Risk over time',
        plain: 'Volatility and Sharpe worked out again each day from the most recent days, so you can see when the risk was high.',
        detail: ['It covers the last 30 trading days unless you change the risk window to 20, 60 or 90. The rolling Sharpe uses the simple average of daily returns, less the daily share of the 4.5% risk-free rate.'],
        code: 'volatility = returns.rolling(30).std() * sqrt(252)\nexcess = returns - 0.045 / 252\nsharpe = excess.rolling(30).mean() / excess.rolling(30).std() * sqrt(252)',
        where: 'Risk Analysis.',
      },
    ],
  },
  {
    id: 'together',
    title: 'How it moves together',
    items: [
      {
        id: 'average-correlation',
        name: 'Correlation',
        plain: 'Whether your stocks rise and fall together. 1 means always, 0 means no link, and −1 means they move in opposite directions.',
        formula: ['correlation', '=', { frac: [['how two stocks move together'], ['spread of one', '×', 'spread of other']] }],
        example: `the average of the three pairs is ${num(d.diversification_score.avg_pairwise_corr)}, which we call moderate.`,
        choice: 'the labels are ours. Below 0.30 is low, up to 0.60 is moderate, and anything above that is high.',
        detail: [
          'The top of the formula is the covariance of the two stocks’ daily returns, and each spread is a standard deviation. This is Pearson correlation.',
          'The single figure is the plain average of every pair, whatever the weights. The grid on Risk Analysis shows each pair.',
          'It only covers the period you pick, and it changes when you change the period. It also says nothing about sectors: three tech companies can look unrelated over a stretch where they happened to drift apart.',
        ],
        code: 'matrix = returns.corr()\nmatrix.values[upper_triangle].mean()',
        where: 'Dashboard, Risk Analysis and Compare.',
      },
      {
        id: 'beta-alpha',
        name: 'Beta and alpha',
        plain: 'Beta is how far you tend to move when the market moves 1%. Alpha is the return the market doesn’t explain.',
        formula: ['your day', '=', 'alpha', '+', 'beta', '×', 'market’s day'],
        example: `beta is ${num(d.beta_alpha.beta)}, so when the market falls 1%, this portfolio tends to fall about \`${d.beta_alpha.beta.toFixed(2)}%\`. Alpha is ${pct(d.beta_alpha.alpha)} a year.`,
        choice: '“the market” is SPY, a fund that tracks the S&P 500, because our price data doesn’t include the index itself. You can pick another benchmark.',
        detail: [
          'Both come from the straight line that best fits your daily returns against the benchmark’s. Beta is its slope. Alpha is where it starts, multiplied by 252.',
          'That is close to Jensen’s alpha but not identical, because the 4.5% risk-free rate isn’t taken off each day first.',
          'SPY charges about 0.09% a year, so it trails the index very slightly.',
        ],
        code: 'beta, daily_alpha = np.polyfit(benchmark_returns, portfolio_returns, deg=1)\nalpha = daily_alpha * 252',
        where: 'Dashboard and Compare, when a benchmark is on.',
      },
    ],
  },
  {
    id: 'ahead',
    title: 'What could happen',
    items: [
      {
        id: 'monte-carlo',
        name: 'Monte Carlo',
        plain: 'A thousand made-up versions of next year, built from how your stocks have moved. It shows a range, not a prediction.',
        formula: ['tomorrow', '=', 'today', '×', '(', '1', '+', 'a random day', ')'],
        example: `the middle result was ${usd(d.monte_carlo.p50_final)}. Nine in ten landed between ${usd(d.monte_carlo.p5_final)} and ${usd(d.monte_carlo.p95_final)}.`,
        choice: 'the random days keep the real links between your stocks, so if two usually fall together, they do here too.',
        detail: [
          'Each of the 1,000 runs lasts 252 trading days. The bear and bull versions take away or add 10 percentage points a year to each stock’s own average.',
          'Two limits matter. Random days are drawn from a bell curve, which makes extreme days rarer than they really are. And the links between stocks are assumed to hold all year, when in a crash they usually tighten. The stress test assumes neither, which is why the app has both.',
          'The links are kept with a Cholesky decomposition of the covariance matrix. If that can’t be done, the run falls back to the whole portfolio’s average and spread.',
        ],
        code: 'L = np.linalg.cholesky(returns.cov())\nday = average_returns + standard_normal() @ L.T\nvalue = value * (1 + day @ weights)',
        where: 'Monte Carlo and Compare.',
      },
      {
        id: 'efficient-frontier',
        name: 'Efficient frontier',
        plain: 'Thousands of other ways to split the same stocks, so you can see whether another mix gave more return for the same risk.',
        choice: 'we try 5,000 random mixes and show the best we find. The exact answer comes from solving an equation, so ours is very close, not perfect.',
        detail: [
          'Besides your own, the two marked mixes are the best Sharpe ratio and the lowest volatility among the 5,000. The line follows the upper edge of the dots.',
          'Random mixes land near an even split slightly more often than extreme ones. With five stocks at most, there are enough dots to cover the area well.',
          'It looks backwards. The best mix of the last three years is not a forecast of the best mix for the next three.',
        ],
        code: 'weights = np.random.random((5000, n_stocks))\nweights = weights / weights.sum(axis=1, keepdims=True)\n# return, volatility and Sharpe for each, then the best of them',
        where: 'Efficient Frontier.',
      },
      {
        id: 'backtesting',
        name: 'Backtest',
        plain: 'How your split did over the period, next to an even split of the same stocks and the benchmark.',
        example: `the portfolio made ${pct(d.annualised_return)} a year. SPY made ${pct(d.beta_alpha.benchmark_return)}.`,
        detail: [
          'All three cover the same trading days, are brought back to their weights every day, and pay no trading costs.',
          'It compares three fixed splits over one stretch of the past. It doesn’t test whether a strategy would keep working.',
        ],
        code: 'yours = returns.dot(weights)\neven  = returns.dot([1 / n] * n)',
        where: 'Backtest.',
      },
    ],
  },
  {
    id: 'behind',
    title: 'Behind the numbers',
    items: [
      {
        id: 'price-data',
        name: 'Price data',
        plain: 'Past prices come from Twelve Data. Live quotes and company figures come from Finnhub. No measure mixes the two.',
        detail: [
          'Prices are daily closes, adjusted for splits and dividends, so a dividend counts as part of your return.',
          'Each stock’s history is kept for up to a day and shared by everyone using Varense. The day’s price is added after 5pm in New York, once it is final.',
          'Company figures are refreshed once a day, and live quotes once a minute. Our free data plan has a limit shared by all visitors, so at busy times the app may ask you to wait a moment.',
          'If your stocks have different histories, the analysis covers the days they all have. The app says so when that shortens the period.',
        ],
      },
      {
        id: 'settings',
        name: 'Fixed settings',
        plain: 'The numbers built into every analysis.',
      },
      {
        id: 'own-scores',
        name: 'Our own scores',
        plain: 'Two figures in the app are Varense’s own, not standard measures: the risk level on the Dashboard and the score on the Valuation tab. Use them as a quick guide.',
        detail: [
          'The risk level runs from 0 to 100. Volatility counts for 40%, max drawdown for 35% and VaR for 25%. Each reaches its maximum at 40%, 60% and 5%. Below 25 is low, below 50 moderate, below 75 elevated, and the rest high.',
          'The valuation score is price-to-sales divided by yearly revenue growth. Lower means you pay less for the growth. Funds, banks and companies whose sales aren’t growing don’t get one, and neither does a company whose reported growth is above 200%, because that is usually a data error.',
        ],
      },
    ],
  },
];

export const settings: Array<[string, string]> = [
  ['Trading days in a year', '252'],
  ['Risk-free rate', '4.5%'],
  ['Risk window', '30 days, or 20, 60 or 90'],
  ['Monte Carlo runs', '1,000 for each of bear, base and bull'],
  ['Efficient frontier mixes', '5,000'],
  ['VaR and CVaR levels', '95% and 99%'],
  ['Stocks in a portfolio', 'Up to 5'],
  ['Period', '1 month to 10 years, or your own dates'],
];

export const disclaimer = 'Varense is an educational tool. It doesn’t recommend anything, and past performance does not guarantee future results.';
