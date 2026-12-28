// Runs on every event before Vercel Web Analytics sends it. /app?tickers=AAPL,MSFT
// carries someone's stocks, so visits are recorded without anything after the "?".
export const withoutQuery = event => ({ ...event, url: event.url.split('?')[0] })
