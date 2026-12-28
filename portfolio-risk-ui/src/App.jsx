import { useState, useEffect, useLayoutEffect, useMemo, useRef } from 'react'
import { Link } from 'react-router-dom'
import axios from 'axios'
import Sidebar from './components/Sidebar'
import Logo from './components/Logo'
import Dashboard, { DashboardSkeleton } from './pages/Dashboard'
import RiskAnalysis, { RiskAnalysisSkeleton } from './pages/RiskAnalysis'
import MonteCarlo from './pages/MonteCarlo'
import Frontier from './pages/Frontier'
import Valuation from './pages/Valuation'
import Backtest from './pages/Backtest'
import Learn from './pages/Learn'
import AuthModal from './components/AuthModal'
import ExportMenu from './components/ExportMenu'
import CompareWrapper from './components/CompareWrapper'
import BusyNotice from './components/BusyNotice'
import StockDrawer from './components/StockDrawer'
import OnboardingTour from './components/OnboardingTour'
import FeedbackButton from './components/FeedbackButton'
import { useComparison } from './hooks/useComparison'
import { useAnalysis } from './hooks/useAnalysis'
import { usePortfolios } from './hooks/usePortfolios'
import { useAuth } from './hooks/useAuth'
import useCompactViewport from './hooks/useCompactViewport'
import useEdgeFade from './hooks/useEdgeFade'
import ErrorBoundary from './components/ErrorBoundary'
import { MenuIcon, SpinnerIcon, UserIcon } from './components/Icons'
import { supportsFinePointer } from './lib/pointer'
import { recentChange } from './lib/recentChange'
import { buildSectorRows, hasTransientFailure } from './lib/sectorExposure'
import { tickersFromSearch } from './lib/tickers'

// Matches api.py's FUNDAMENTALS_FAILURE_TTL exactly — that's how long the
// backend caches a transient failure before it'll actually attempt Finnhub
// again, so retrying any sooner from here would just re-read the same
// cached failure. One retry only (see the effect below) — not a poll loop.
const SECTOR_RETRY_DELAY_MS = 60_000

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'

const TABS = [
  { id: 'dashboard',  label: 'Dashboard' },
  { id: 'risk',       label: 'Risk Analysis' },
  { id: 'montecarlo', label: 'Monte Carlo' },
  { id: 'frontier',   label: 'Efficient Frontier' },
  { id: 'valuation',  label: 'Valuation' },
  { id: 'compare',    label: 'Compare' },
  { id: 'backtest',   label: 'Backtest' },
  { id: 'learn',      label: 'Learn' },
]

export default function App() {
  // /app?tickers=AAPL,MSFT, from the landing page: those holdings, split evenly, are
  // run straight away and the app opens on the stress test. null without the parameter.
  const [link] = useState(() => tickersFromSearch(window.location.search))
  const [activeTab, setActiveTab]       = useState(link?.tickers ? 'risk' : 'dashboard')
  const [showAuth, setShowAuth]         = useState(false)
  const [drawerTicker, setDrawerTicker] = useState(null)
  const [drawerWeight, setDrawerWeight] = useState(null)
  // null = not fetched yet, or the whole request failed outright (a
  // network error, not a per-ticker one) — render nothing. Once fetched,
  // every portfolio ticker lands in some row (a real sector, or one of the
  // two named exception rows — see lib/sectorExposure.js's buildSectorRows)
  // so this is effectively never `[]` for a non-empty portfolio anymore;
  // SectorChart.jsx's own "this portfolio is all funds/ETFs" explanatory
  // state now checks the rows' own `kind` instead of an empty array.
  const [sectorData, setSectorData]     = useState(null)
  const [sectorLoading, setSectorLoading] = useState(false)
  // Stress test (Risk Analysis tab) and Valuation fundamentals each live
  // only in that tab's own component state by default — never fetched by
  // App.jsx itself the way sectorData is — so there was previously no
  // in-memory copy the Full report PDF export could read without a new
  // request. These two are that copy: StressTest.jsx/Valuation.jsx report
  // their own successful fetch up through onStressTestLoaded/
  // onValuationLoaded (passed down below), purely additive — neither
  // component's own state, fetching, or rendering changes. null here means
  // "that tab hasn't been opened (and successfully loaded) since the
  // current portfolio was run" — the export's own placeholder copy depends
  // on telling that apart from "fetched but came back empty", which is why
  // each callback is only ever invoked with the real array, never with an
  // empty-on-error placeholder.
  const [stressTestData, setStressTestData] = useState(null)
  const [valuationData, setValuationData]   = useState(null)
  // Sector composition only depends on which tickers (and at what weights)
  // are in the portfolio — not on the analysis result itself. `data`
  // updates twice per run now (the fast summary, then the background full
  // response replacing it once it lands), and without this the effect
  // below re-fires — a second /api/fundamentals round-trip and a "Loading
  // sector exposure…" flicker — for the exact same portfolio composition.
  const sectorFetchKeyRef = useRef(null)
  // Both refs, not effect-local state — the effect below intentionally
  // no-ops (via the fetchKey guard above) when `data`'s heavy-tier update
  // lands for the *same* composition, and React still tears down and
  // re-runs the effect's own cleanup on every one of those no-ops. A
  // pending retry timeout stored in an effect-local variable would get
  // silently cancelled by that teardown before it ever fired; a ref
  // survives it, the same reason sectorFetchKeyRef itself is a ref.
  const sectorRetryTimeoutRef = useRef(null)
  // Has this specific composition already used its one retry? Reset only
  // when the composition actually changes (below), not on the harmless
  // same-composition re-runs above.
  const sectorRetriedRef = useRef(false)
  const tabBarRef = useRef(null)
  const tabRefs   = useRef({})
  // Below --breakpoint-tablet the sidebar is a closed-by-default off-canvas
  // drawer (see .sidebar-shell, index.css) — this is the single source of
  // truth for open/closed, shared by the hamburger, the backdrop, and
  // Sidebar's own Escape/focus-trap handling. Meaningless at 1024px+ (CSS
  // resets the sidebar to a normal column regardless of this value).
  const [sidebarOpen, setSidebarOpen] = useState(false)
  // OnboardingTour's anchors all live inside the sidebar — while it's
  // running, the drawer needs to stay open and Run Analysis (step 4's own
  // anchor) must not auto-close it out from under the tour.
  const [tourActive, setTourActive]   = useState(false)
  // Read when a run finishes: the tour's last step starts one and ends the tour.
  const tourActiveRef = useRef(false)
  tourActiveRef.current = tourActive

  const { user, loading: authLoading, signInWithGoogle, signInWithEmail, signUpWithEmail, signOut } = useAuth()
  const analysis = useAnalysis(link?.tickers)
  const { portfolios, savePortfolio, deletePortfolio } = usePortfolios(user)
  const compB = useComparison()
  const { data, run, loading, error, hasRun, heavyLoading, heavyError, runAnalysis, tickers, weights } = analysis
  const { rateLimited, heavyRateLimited, retryRun, retryHeavy } = analysis
  const isCompactViewport = useCompactViewport()

  // The Full report PDF's own Compare section (lib/exportFullReportPdf.js)
  // needs Portfolio B's data the same way it needs `data`/`sectorData` —
  // plain prop plumbing of state App.jsx already holds via useComparison(),
  // not a new fetch. Shaped once here rather than passed as raw `compB` so
  // both export trigger points (ExportMenu below, Sidebar's own ExportPDF)
  // read the same small, stable object instead of each picking fields off
  // compB themselves.
  const comparisonForExport = { hasRun: compB.hasRun, data: compB.data, tickers: compB.run?.tickers, weights: compB.run?.weights }

  useEffect(() => {
    if (!data || !tickers.length) {
      setSectorData(null)
      setSectorLoading(false)
      sectorFetchKeyRef.current = null
      if (sectorRetryTimeoutRef.current) {
        clearTimeout(sectorRetryTimeoutRef.current)
        sectorRetryTimeoutRef.current = null
      }
      sectorRetriedRef.current = false
      return
    }
    const fetchKey = `${tickers.join(',')}|${weights.join(',')}`
    if (fetchKey === sectorFetchKeyRef.current) return   // heavy tier just replaced `data` for the same run — nothing to refetch

    // A genuinely new composition (not just the heavy tier landing) — any
    // retry still pending for the *previous* composition is now chasing a
    // portfolio that no longer exists, and this new one gets its own fresh
    // chance at the one retry below.
    if (sectorRetryTimeoutRef.current) {
      clearTimeout(sectorRetryTimeoutRef.current)
      sectorRetryTimeoutRef.current = null
    }
    sectorRetriedRef.current = false
    sectorFetchKeyRef.current = fetchKey

    // Staleness is judged against the ref at resolution time, not an
    // effect-cleanup flag — React tears down this effect's closure (and
    // would flip a local `cancelled` flag) the moment `data` changes again,
    // which now happens for reasons unrelated to this fetch (the heavy tier
    // landing). A closure-scoped flag would falsely mark this in-flight
    // request "cancelled" and its .finally() would then skip clearing
    // sectorLoading, leaving the spinner stuck forever even though nothing
    // is actually wrong. Comparing against the ref only treats a request as
    // stale when a *different* portfolio has genuinely superseded it.
    const fetchSectorData = (isRetry) => {
      if (!isRetry) setSectorLoading(true)
      axios.get(`${API}/api/fundamentals?tickers=${tickers.join(',')}`)
        .then(res => {
          if (sectorFetchKeyRef.current !== fetchKey) return
          setSectorData(buildSectorRows(res.data.tickers, tickers, weights))

          // One retry only: schedule it the first time a response for this
          // composition comes back with a transient failure, never again
          // after that (whether the retry itself succeeds or not) — see
          // sectorRetriedRef's own comment.
          if (!sectorRetriedRef.current && hasTransientFailure(res.data.tickers)) {
            sectorRetriedRef.current = true
            sectorRetryTimeoutRef.current = setTimeout(() => {
              sectorRetryTimeoutRef.current = null
              if (sectorFetchKeyRef.current !== fetchKey) return
              fetchSectorData(true)
            }, SECTOR_RETRY_DELAY_MS)
          }
        })
        .catch(() => { if (sectorFetchKeyRef.current === fetchKey) setSectorData(null) })
        .finally(() => { if (sectorFetchKeyRef.current === fetchKey && !isRetry) setSectorLoading(false) })
    }

    fetchSectorData(false)
  }, [data])

  // Place the gradient underline (14px in from each side of the active tab)
  // and keep that tab in view when the bar overflows. scrollLeft rather than
  // scrollIntoView(), which would scroll the app frame's clipped ancestors
  // too. Measured again when the bar resizes or the fonts arrive.
  const [underline, setUnderline] = useState(null)
  useLayoutEffect(() => {
    const bar = tabBarRef.current
    const measure = () => {
      const tab = tabRefs.current[activeTab]
      if (!tab) return
      setUnderline({ width: tab.offsetWidth - 28, transform: `translateX(${tab.offsetLeft + 14}px)` })
      bar.scrollLeft = tab.offsetLeft - (bar.clientWidth - tab.offsetWidth) / 2
    }
    measure()
    document.fonts?.ready.then(measure)
    const observer = new ResizeObserver(measure)
    observer.observe(bar)
    return () => observer.disconnect()
  }, [activeTab])
  useEdgeFade(tabBarRef)

  // Mouse-wheel reachability for the tab bar (RESPONSIVE_AUDIT.md's 1280px
  // nav-fit fix, item 2). `overflowX:'auto'` already scrolls by touch-drag,
  // but a plain vertical wheel gesture over it scrolls the *page*, not the
  // nav — a mouse/trackpad user had no gesture at all that reached a tab
  // past the visible edge. (pointer: fine) only, computed once at module
  // load (lib/pointer.js — same convention as supportsHover): touch
  // behaviour is completely untouched, this only adds a second input path
  // for a pointer type that previously had none.
  useEffect(() => {
    if (!supportsFinePointer) return
    const container = tabBarRef.current
    if (!container) return

    const handleWheel = (e) => {
      if (container.scrollWidth <= container.clientWidth) return
      // Only take over a predominantly-vertical gesture — a trackpad's own
      // native horizontal scroll (deltaX already the larger component) is
      // left alone, so this never fights an input that can already move
      // the row by itself.
      if (Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return
      e.preventDefault()
      container.scrollLeft += e.deltaY
    }

    container.addEventListener('wheel', handleWheel, { passive: false })
    return () => container.removeEventListener('wheel', handleWheel)
  }, [])

  // Open the drawer the moment the tour starts. A no-op visually at
  // 1024px+ (CSS ignores sidebarOpen there), so this doesn't need its own
  // width check.
  useEffect(() => {
    if (tourActive) setSidebarOpen(true)
  }, [tourActive])

  // A failed run otherwise leaves the drawer open on a compact viewport —
  // today's behaviour, kept for every other error. The rate-limit busy
  // state is the one exception: its message and Try again button render
  // behind the open drawer there (see lib/rateLimit.js), so this closes it
  // the same way a successful run does. Sidebar stays mounted either way —
  // only its open/closed CSS state changes, so its inputs are untouched.
  // Same tourActive guard as the open-on-tour-start effect above, for the
  // same reason: Run Analysis is itself one of the tour's anchors.
  useEffect(() => {
    if (rateLimited && isCompactViewport && !tourActive) setSidebarOpen(false)
  }, [rateLimited, isCompactViewport, tourActive])

  const closeSidebarDrawer = () => setSidebarOpen(false)

  // Stress test / valuation results belong to the portfolio that produced
  // them — cleared the instant a new run starts, not when it resolves, so
  // a report exported mid-run (or for a portfolio nobody re-opened either
  // tab for) can never mix in a previous portfolio's figures. Unconditional
  // on every Run Analysis click, including a re-run of the same tickers —
  // simplest correct behaviour, and matches `data` itself, which also
  // doesn't try to diff "did anything actually change" before refetching.
  const handleRunAnalysis = (customDates) => {
    setStressTestData(null)
    setValuationData(null)
    runAnalysis(customDates, () => { if (!tourActiveRef.current) closeSidebarDrawer() })
  }

  // Before the first paint, so the start screen doesn't flash past.
  const linkStep = useRef(link?.tickers ? 'run' : null)
  useLayoutEffect(() => {
    if (linkStep.current !== 'run') return
    linkStep.current = 'scroll'
    handleRunAnalysis(null)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  useEffect(() => {
    if (!hasRun || linkStep.current !== 'scroll') return
    linkStep.current = null
    const card = document.querySelector('.stress-card')
    if (!card) return   // they moved to another tab while it ran
    card.tabIndex = -1
    // Its own scroller only: scrollIntoView() would move the clipped app frame too.
    const scroller = card.closest('.tab-page')
    scroller.scrollTop += card.getBoundingClientRect().top - scroller.getBoundingClientRect().top
    card.focus({ preventScroll: true })
  }, [hasRun])

  const handleLoadPortfolio = (p) => {
    analysis.setTickers(p.tickers)
    analysis.setWeightsAll(p.weights)
    analysis.setPeriod(p.period)
    analysis.setPortfolioValue(p.portfolio_value)
  }

  // The drawer's chart comes from the last run's own prices: no request. A ticker
  // that run didn't cover has none, and the drawer leaves the chart out.
  const drawerHistory = useMemo(
    () => recentChange(data?.per_ticker_cumulative_returns?.[drawerTicker]),
    [data, drawerTicker],
  )

  const openDrawer = (ticker, weight) => {
    setDrawerTicker(ticker)
    setDrawerWeight(weight ?? null)
  }

  const closeDrawer = () => {
    setDrawerTicker(null)
    setDrawerWeight(null)
  }

  const initials = user?.email?.slice(0, 2).toUpperCase()

  const needsRun = !hasRun && activeTab !== 'learn' && activeTab !== 'valuation'

  return (
    <div className="app-shell">
      {showAuth && (
        <AuthModal
          onSignInGoogle={signInWithGoogle}
          onSignInEmail={signInWithEmail}
          onSignUpEmail={signUpWithEmail}
          onClose={() => setShowAuth(false)}
        />
      )}

      <StockDrawer
        ticker={drawerTicker}
        weight={drawerWeight}
        history={drawerHistory}
        onClose={closeDrawer}
      />

      {/* A link with tickers starts its own run. The tour waits for a plain visit. */}
      {!link && <OnboardingTour onActiveChange={setTourActive} />}

      {/* Hidden by CSS at 1024px and up, where the sidebar is a column. */}
      {sidebarOpen && <div className="sidebar-backdrop" onClick={closeSidebarDrawer} />}

      <Sidebar
        {...analysis}
        setWeightsAll={analysis.setWeightsAll}
        onRun={handleRunAnalysis}
        loading={loading}
        portfolios={portfolios}
        onSavePortfolio={savePortfolio}
        onLoadPortfolio={handleLoadPortfolio}
        onDeletePortfolio={deletePortfolio}
        user={user}
        authLoading={authLoading}
        onSignOut={signOut}
        onShowAuth={() => setShowAuth(true)}
        onTickerClick={openDrawer}
        drawerOpen={sidebarOpen}
        tourActive={tourActive}
        onCloseDrawer={closeSidebarDrawer}
        sectorData={sectorData}
        comparison={comparisonForExport}
        stressTestData={stressTestData}
        valuationData={valuationData}
      />

      <div className="app-column">
        <header className="app-header">
          <button
            type="button"
            className="sidebar-hamburger"
            onClick={() => setSidebarOpen(o => !o)}
            aria-label={sidebarOpen ? 'Close sidebar' : 'Open sidebar'}
            aria-expanded={sidebarOpen}
          >
            <MenuIcon size={18} stroke={1.5} />
          </button>

          <nav className="tab-bar" aria-label="Sections">
            <div ref={tabBarRef} className="tab-bar-scroll">
              {TABS.map(tab => {
                const unlocked = hasRun || ['dashboard', 'valuation', 'compare', 'learn'].includes(tab.id)
                return (
                  <button
                    key={tab.id}
                    type="button"
                    ref={el => { tabRefs.current[tab.id] = el }}
                    onClick={() => unlocked && setActiveTab(tab.id)}
                    aria-current={activeTab === tab.id ? 'page' : undefined}
                    aria-disabled={!unlocked || undefined}
                    title={unlocked ? undefined : 'Run an analysis first'}
                    className="app-tab-btn"
                  >
                    {tab.label}
                  </button>
                )
              })}
              {underline && <span className="tab-underline" style={underline} />}
            </div>
          </nav>

          <FeedbackButton user={user} />

          {hasRun && (
            <div className="header-export-actions">
                <ExportMenu
                  data={data} tickers={tickers} weights={weights}
                  portfolioValue={analysis.portfolioValue}
                  sectorData={sectorData}
                  comparison={comparisonForExport}
                  stressTestData={stressTestData}
                  valuationData={valuationData}
                />
            </div>
          )}

          {/* On a phone these move into the sidebar, and the icon below opens it. */}
          <div className="header-account-actions">
            {authLoading ? null : user ? (
              <>
                <button type="button" className="btn-quiet" onClick={signOut}>Sign out</button>
                <div className="avatar" title={user.email}>{initials}</div>
              </>
            ) : (
              <button type="button" className="btn-outline" onClick={() => setShowAuth(true)}>Sign in</button>
            )}
          </div>
          <button
            type="button"
            className="header-account-indicator"
            data-signed-in={user ? '' : undefined}
            onClick={() => setSidebarOpen(true)}
            aria-label={user ? 'Signed in, open account menu' : 'Signed out, open account menu'}
          >
            <UserIcon size={18} stroke={1.5} />
          </button>
        </header>

        <main className="app-main">
          {error && (rateLimited
            ? <BusyNotice onRetry={retryRun} />
            : <div className="notice" role="alert">{error}</div>)}

          {link?.error && !hasRun && !loading && (
            <div className="notice" role="alert">The stocks in that link can’t be used. {link.error}</div>
          )}

          {loading && (activeTab === 'dashboard' || activeTab === 'risk' ? (
            <div className="tab-panel">{activeTab === 'dashboard' ? <DashboardSkeleton /> : <RiskAnalysisSkeleton />}</div>
          ) : (
            <div className="start tab-panel" role="status">
              <SpinnerIcon size={24} stroke={1.5} style={{ color: 'var(--text-3)' }} />
              <p>Fetching data and running the analysis. Taking longer than usual? A quick refresh usually does the trick.</p>
            </div>
          ))}

          {!loading && needsRun && (
            <div className="start tab-panel">
              <Logo variant="mark" size={44} />
              <h1 className="heading">See what your risk looks like</h1>
              <p>
                {link?.tickers ? 'Your stocks are already loaded.' : 'Your portfolio is already loaded with three tech stocks.'} Press Run analysis to see what your risk actually looks like.
                {!user && <>{' '}<button type="button" className="btn-text" style={{ font: 'inherit' }} onClick={() => setShowAuth(true)}>Sign in</button> to save your portfolios.</>}
              </p>
              <ul className="start-list">
                {['VaR & CVaR', 'Sharpe & Sortino', 'Monte Carlo', 'Efficient Frontier', 'Beta & Alpha'].map(f => (
                  <li key={f} className="pill">{f}</li>
                ))}
              </ul>
            </div>
          )}

          {!loading && !needsRun && (
            <div className="tab-panel">
              <ErrorBoundary resetKey={activeTab}>
              {activeTab === 'dashboard'  && <Dashboard  data={data} run={run} onTickerClick={openDrawer} sectorData={sectorData} sectorLoading={sectorLoading} heavyError={heavyError} heavyLoading={heavyLoading} />}
              {activeTab === 'risk'       && <RiskAnalysis data={data} run={run} tickers={tickers} weights={weights} portfolioValue={analysis.portfolioValue} onTickerClick={openDrawer} onStressTestLoaded={setStressTestData} />}
              {activeTab === 'montecarlo' && <MonteCarlo  data={data} heavyLoading={heavyLoading} heavyError={heavyError} heavyRateLimited={heavyRateLimited} onRetryHeavy={retryHeavy} />}
              {activeTab === 'frontier'   && <Frontier    data={data} run={run} onTickerClick={openDrawer} tickers={tickers} weights={weights} heavyLoading={heavyLoading} heavyError={heavyError} heavyRateLimited={heavyRateLimited} onRetryHeavy={retryHeavy} />}
              {activeTab === 'valuation'  && <Valuation   tickers={tickers} onTickerClick={openDrawer} onValuationLoaded={setValuationData} />}
              {activeTab === 'compare'    && (
                <CompareWrapper
                  dataA={data} runA={run} compB={compB} portfolios={portfolios}
                  heavyLoading={heavyLoading} heavyError={heavyError} heavyRateLimited={heavyRateLimited} onRetryHeavy={retryHeavy}
                />
              )}
              {activeTab === 'backtest'   && <Backtest data={data} tickers={tickers} weights={weights} heavyLoading={heavyLoading} heavyError={heavyError} heavyRateLimited={heavyRateLimited} onRetryHeavy={retryHeavy} />}
              {activeTab === 'learn' && <Learn />}
              </ErrorBoundary>
            </div>
          )}
        </main>

        <footer className="app-footer">
          <span>Varense · educational tool only. Not financial advice. Past performance does not guarantee future results.</span>
          <span className="app-footer-links">
            {/* FeedbackButton.jsx puts its desktop link here. */}
            <span id="footer-feedback-slot" />
            <Link to="/privacy">Privacy</Link>
            <Link to="/terms">Terms</Link>
          </span>
        </footer>
      </div>
    </div>
  )
}
