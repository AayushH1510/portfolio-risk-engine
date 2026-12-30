import { TrustPage, TrustSection } from '../components/TrustPage'
import { legalMeta } from '../content/landing'

export default function Privacy() {
  return (
    <TrustPage meta={legalMeta.privacy} title="Privacy Policy" updated="December 29, 2026">
      <TrustSection heading="What we collect">
        <p>
          If you sign in, we collect your <strong>email address</strong> through Supabase Authentication -
          we never see or store your password directly. If you sign in with Google, Google also passes on the{' '}
          <strong>name and profile picture</strong> on your Google account, which are stored with your sign-in;
          Varense does not use them.
        </p>
        <p>
          If you save a portfolio, we store the <strong>tickers and weights</strong> you chose to save,
          along with the name you gave it, the portfolio value and the time period you configured. We don't
          ask for your address, phone number, or anything else beyond what's needed to make "saved portfolios"
          work.
        </p>
        <p>
          If you send feedback, we store <strong>what you wrote</strong>, the type of feedback you picked and
          the page you sent it from, and, if you are signed in, your account's ID.
        </p>
        <p>
          We use <strong>Vercel Web Analytics</strong> to see how many people visit the site and which
          pages they land on. It's anonymous and cookieless - it doesn't use tracking cookies, doesn't
          build a profile of you across visits, and isn't linked to your account or email even if you're
          signed in. The stocks in a link to the app are removed before a visit is recorded.
        </p>
        <p>
          We do not collect any payment information, because Varense does not currently process payments.
        </p>
      </TrustSection>

      <TrustSection heading="Market data">
        <p>
          Varense uses two third-party market data providers, each for a different part of the app.{' '}
          <strong>Twelve Data</strong> powers portfolio analysis, backtesting, and Monte Carlo
          simulation - the historical price data your risk metrics are calculated from.{' '}
          <strong>Finnhub</strong> powers the individual stock drawer, the Valuation tab and the
          sector breakdown - real-time quotes and company fundamentals for the tickers you analyse.
        </p>
        <p>
          Both are public market information, not personal data about you, and neither is linked to your
          account. They receive the tickers you analyse from our server, without your name, email or
          account.
        </p>
      </TrustSection>

      <TrustSection heading="How we use your data">
        <p>
          Your email is used solely to authenticate you and let you save/load portfolios across sessions.
          Your saved portfolio data is used solely to show it back to you when you sign in. We don't use
          your data for advertising, profiling, or any purpose beyond running the app.
        </p>
      </TrustSection>

      <TrustSection heading="We don't sell your data">
        <p>
          We do not sell, rent, or trade your personal data to third parties, ever. Full stop.
        </p>
      </TrustSection>

      <TrustSection heading="Your control over your data">
        <p>
          You can delete any saved portfolio at any time from within the app. If you'd like your account
          and all associated data fully removed, contact us and we'll take care of it.
        </p>
      </TrustSection>

      <TrustSection heading="Changes to this policy">
        <p>
          Varense is an early-stage, actively developed product. We may update this policy as the product
          evolves - significant changes will be reflected by updating the date at the top of this page.
        </p>
      </TrustSection>

      <TrustSection heading="Contact">
        <p>
          Questions about this policy or your data? Reach out at{' '}
          <a href="mailto:aayushdxb1510@gmail.com">aayushdxb1510@gmail.com</a>.
        </p>
      </TrustSection>
    </TrustPage>
  )
}
