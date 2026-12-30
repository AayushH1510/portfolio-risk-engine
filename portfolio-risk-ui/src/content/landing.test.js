import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import * as copy from './landing.ts'
import { meta as methodology } from './methodology.ts'
import { SAMPLE } from './sampleData.js'
import { fmtMoneyFull, fmtPct, fmtRatio } from '../lib/format.js'
import { withMeta } from '../lib/pageMeta.js'
import { MAX_TICKERS, parseTickers } from '../lib/tickers.js'
import { undelta } from '../components/landing/lines.js'

const json = name => JSON.parse(readFileSync(new URL(`./home/${name}.json`, import.meta.url)))
const [crash, fan, ask] = ['crashes', 'fan', 'ask'].map(json)
const { data, growth, fall, benchmarkDrawdown } = SAMPLE
const START = 10000
const has = (text, ...parts) => parts.forEach(p => assert.ok(text.includes(p), `"${p}" is not in "${text}"`))
const words = value => (typeof value === 'string' ? [value] : value && typeof value === 'object' ? Object.values(value).flatMap(words) : [])

test('the copy has no em dashes', () => {
  for (const text of words({ ...copy })) assert.ok(!text.includes('—'), text)
})

test('the hero matches the 2008 line', () => {
  const { points, peak, low, back, backDate } = crash.line
  const at = day => points.find(p => p[0] === day)[1]
  const { start, low: bottom, back: even, description } = copy.hero.chart
  assert.equal(at(peak), START)
  assert.equal(start[0], fmtMoneyFull(START))
  // The low as the stress test rounds it, and as the line draws it.
  assert.equal(bottom[0], fmtMoneyFull(START * (1 + crash.losses[0])))
  assert.ok(Math.abs(at(low) - START * (1 + crash.losses[0])) <= 5)
  assert.equal(Math.min(...points.map(p => p[1])), at(low))
  assert.ok(at(back) >= START && points.every(([d, v]) => d <= peak || d >= back || v < START))
  assert.ok(backDate.startsWith('2010-04'))
  has(even.join(' '), 'Apr 2010')
  has(description, bottom[0], 'April 2010')
  assert.ok(parseTickers(copy.hero.tickers).tickers.length === 3)
})

test('the page title, description and share text repeat the hero', () => {
  const html = readFileSync(new URL('../../index.html', import.meta.url), 'utf8')
  const { headline } = copy.hero
  const lead = copy.hero.lead.join(' ')
  const meta = name => html.match(new RegExp(`(?:name|property)="${name}" content="([^"]*)"`))[1]
  for (const name of ['og:title', 'twitter:title']) assert.equal(meta(name), headline.join(' '))
  for (const name of ['description', 'og:description', 'twitter:description']) assert.ok(meta(name).startsWith(lead), name)
  has(meta('og:image:alt'), headline.join(' '), lead)
  assert.equal(html.match(/<title>(.*)<\/title>/)[1], copy.siteMeta.title)
  assert.equal(meta('description'), copy.siteMeta.description)
  assert.ok(!html.includes('downside'))
})

for (const [page, own] of Object.entries({ about: copy.about.meta, methodology, ...copy.legalMeta })) test(`the /${page} file has its own title, description and share text`, () => {
  const html = withMeta(readFileSync(new URL('../../index.html', import.meta.url), 'utf8'), own)
  const { title, description, share, url } = own
  assert.ok(url.endsWith(`/${page}`))
  has(html, `<title>${title}</title>`, `name="description" content="${description}"`, `property="og:url" content="${url}"`)
  for (const kind of ['property="og', 'name="twitter']) has(html, `${kind}:title" content="${share}"`, `${kind}:description" content="${description}"`)
  assert.ok(!html.includes(copy.hero.lead.join(' ') + ' Plus'))
})

test('the footer works from every page, and only promises what the page has', () => {
  const landing = ['../pages/Landing.jsx', '../components/landing/Tour.jsx'].map(f => readFileSync(new URL(f, import.meta.url), 'utf8')).join()
  for (const { href } of copy.footer.columns.flatMap(c => c.links)) {
    assert.ok(/^(\/|https:)/.test(href), href)
    if (href.startsWith('/#')) has(landing, `id="${href.slice(2)}"`)
  }
  for (const { href } of copy.nav) assert.ok(href.startsWith('#'))
})

test('the questions that quote a limit agree with the code', () => {
  const about = text => copy.questions.items.find(q => q.question.includes(text))
  assert.equal(copy.questions.items.length, 11)
  assert.equal(MAX_TICKERS, 5)
  has(about('Which stocks').answer, 'five')
  assert.equal(about('numbers').link.href, '/methodology')
})

test('sections 3, 6, 7 and 8 match the recorded run', () => {
  const signed = (v, digits = 1) => fmtPct(v, { digits, signed: true })
  const [you, spy] = [growth.at(-1).portfolio, growth.at(-1).benchmark]
  assert.equal(copy.what.gain[0], signed(data.annualised_return))
  assert.equal(copy.what.fall[0], fmtPct(data.max_drawdown))
  has(copy.what.description, fmtPct(you), fmtPct(-data.max_drawdown))
  // The red stretch is the real fall: from the peak to the low.
  const [a, b] = fall.map(i => 1 + growth[i].portfolio)
  assert.ok(Math.abs(b / a - 1 - data.max_drawdown) < 0.005)

  const [, worst, day, corr] = copy.inside.steps
  has(worst.why, fmtMoneyFull(-data.max_drawdown * START))
  has(day.what, `$${Math.round(-data.var_cvar.var_dollar)}.`, `$${Math.round(-data.var_cvar.cvar_dollar)}.`)
  has(corr.what, fmtRatio(data.diversification_score.avg_pairwise_corr))

  assert.equal(copy.ask.market.you[0], signed(you))
  assert.equal(copy.ask.market.benchmark[0], signed(spy))
  has(copy.ask.market.description, fmtPct(you), fmtPct(spy))
  has(copy.ask.market.body, fmtPct(-data.max_drawdown, { digits: 0 }), fmtPct(-benchmarkDrawdown, { digits: 0 }))
  assert.ok(you > spy)

  assert.equal(copy.ask.day.figure[0], fmtMoneyFull(data.var_cvar.var_dollar))
  has(copy.method.lead, `$${Math.round(-data.var_cvar.var_dollar)}`, fmtPct(-data.var_cvar.var_pct, { digits: 2 }))
})

test('the daily bars count every day, the far ones in the last bar', () => {
  const { counts, losing, beyond } = ask.histogram
  assert.equal(counts.reduce((a, b) => a + b), data.period.n_days - 1)
  assert.equal(beyond, 1)
  has(copy.ask.day.description, 'The last bar also counts the one day')
  // Whole bars beyond VaR 95%: 5% of days, less the ones in the bar it falls in.
  assert.equal(counts.slice(0, losing).reduce((a, b) => a + b), 38)
})

test('the better mix matches the frontier', () => {
  const { n, best, bestWeights, yours } = ask.frontier
  has(copy.ask.mix.body, n.toLocaleString('en-US'), 'dropping Microsoft')
  assert.ok(bestWeights.MSFT < 0.005)
  assert.equal(copy.ask.mix.best[1], fmtPct(best.ret))
  assert.equal(copy.ask.mix.yours[1], fmtPct(yours.ret))
  assert.equal(copy.ask.mix.yours[1], fmtPct(data.annualised_return))
})

test('the simulated years: strands, medians and end values agree', () => {
  assert.equal(fan.base.win, data.monte_carlo.prob_profit)
  assert.equal(fan.base.ends[1], Math.round(data.monte_carlo.p50_final))
  for (const { value } of copy.next.scenarios) {
    const { win, ends, losing, median, paths } = fan[value]
    assert.equal(paths.length, 80)
    const last = paths.map(p => undelta(p, fan.unit).at(-1))
    // Red strands come first, and are the ones that end below the start.
    last.forEach((v, i) => assert.ok(i < losing ? v <= START : v >= START))
    assert.ok(Math.abs(losing / 80 - (1 - win)) < 0.02)
    assert.ok(Math.abs(undelta(median, fan.unit).at(-1) - ends[1]) <= fan.unit)
    assert.ok(ends[0] > ends[1] && ends[1] > ends[2])
  }
})
