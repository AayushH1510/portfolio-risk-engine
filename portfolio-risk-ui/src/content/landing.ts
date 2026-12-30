/**
 * landing.ts: the words on the landing page and /about, and the footer of every
 * site page. Components in components/landing/ do the layout.
 *
 * Every figure written here comes from the recorded run (content/sampleData.js,
 * content/home/*.json) or from the code. landing.test.js checks each one against
 * its source, so a new recording that changes a number fails the tests until the
 * sentence is updated.
 */
import { APP_VERSION } from '../lib/version.js';

export interface Link {
  label: string;
  href: string;
  /** The app's buttons: 'primary' = mint fill, 'secondary' = outlined, 'quiet' = text only */
  newTab?: boolean;
}

// Vite: only VITE_-prefixed vars reach the client.
export const APP_URL: string = import.meta.env?.VITE_APP_URL ?? '/app';

const LINKEDIN = 'https://www.linkedin.com/in/aayush-hariharan/';

export const brand = { name: 'Varense', version: APP_VERSION };

export const nav: Link[] = [
  { label: 'What it does', href: '#what' },
  { label: 'Next year', href: '#next' },
  { label: 'Past crashes', href: '#crashes' },
  { label: 'Look inside', href: '#inside' },
  { label: 'Questions', href: '#questions' },
];
export const navAction: Link = { label: 'Open the app', href: APP_URL };

// The section links are full paths: the footer is on every site page.
export const footer = {
  disclaimer: 'Varense is an educational tool. It is not financial advice, and past performance does not guarantee future results.',
  columns: [
    { heading: 'Product', links: [
      { label: 'What it does', href: '/#what' },
      { label: 'Look inside', href: '/#inside' },
      { label: 'Open the app', href: APP_URL },
    ] },
    { heading: 'Method', links: [
      { label: 'Methodology', href: '/methodology' },
      { label: 'Questions', href: '/#questions' },
    ] },
    { heading: 'About', links: [
      { label: 'Why I built this', href: '/about' },
      { label: 'LinkedIn', href: LINKEDIN, newTab: true },
    ] },
    { heading: 'Legal', links: [
      { label: 'Privacy', href: '/privacy' },
      { label: 'Terms', href: '/terms' },
    ] },
  ] as Array<{ heading: string; links: Link[] }>,
  copyright: `© ${new Date().getFullYear()} Varense`,
  tagline: 'Built for people who read the footnotes.',
};

export const hero = {
  headline: ['You know the upside.', 'What about the rest?'],
  lead: ['See what a crash would do to your stocks,', 'before one happens.'],
  inputLabel: 'Your stocks',
  tickers: 'AAPL, MSFT, GOOGL',
  action: 'See my risk',
  note: 'Free, no account',
  chart: {
    start: ['$10,000', 'Dec 2007'],
    low: ['$4,260', 'Nov 2008'],
    back: ['Back to even,', 'Apr 2010'],
    caption: '$10,000 in Apple, Microsoft and Google, kept at the same split all the way through.',
    description: 'A $10,000 portfolio of Apple, Microsoft and Google falls to $4,260 in November 2008 and returns to $10,000 in April 2010.',
  },
};

export const what = {
  heading: 'Good years can hide a very bad fall.',
  body: 'Cars are crash-tested before anyone drives them. Varense is a risk engine, which does the same for investments: it finds out how badly things could go, and puts it in dollars.',
  gain: ['+21.4%', 'a year, for three years. This is the number you usually see.'],
  fall: ['−26.3%', 'on the way there. Same stocks, same three years.'],
  description: 'Three years of growth for the same portfolio, ending 78.5% up, with a fall of 26.3% on the way marked in red.',
};

export const next = {
  heading: 'Live next year a thousand times before it happens.',
  body: 'Nobody can tell you what next year holds. So Varense runs it 1,000 times, using how your stocks have really moved, and shows you the whole spread. It’s called a Monte Carlo simulation. The red lines lose money.',
  scenarios: [
    { value: 'bear', label: 'Bear market' },
    { value: 'base', label: 'Normal' },
    { value: 'bull', label: 'Bull market' },
  ],
  win: 'of those years made money',
  start: ['$10,000', 'today'],
  ends: ['a good year', 'the middle one', 'a bad year'],
};

export const crashes = {
  heading: 'What if it had been your money?',
  amountLabel: 'Amount invested',
  body: 'Apple, Microsoft and Google again. In the app, it’s whatever you own.',
  rows: [
    { name: 'The 2008 financial crisis', when: 'Dec 2007 to Nov 2008', back: 'back to even about 17 months after the low' },
    { name: 'The COVID crash', when: 'Feb to Mar 2020', back: 'back to even about 11 weeks after the low' },
    { name: 'The 2022 rate shock', when: 'Jan to Nov 2022', back: 'back to even about 8 months after the low' },
  ],
  closing: 'All three recovered in the end. Would you have held on?',
};

export const inside = {
  heading: 'Have a look around.',
  body: 'This is the real dashboard. Click a number to see what that part tells you.',
  description: 'The Varense dashboard for a portfolio of Apple, Microsoft and Google: the inputs on the left, then the largest fall, the risk figures, a growth chart and a risk gauge.',
  // `dot` is where the numbered dot sits, as a share of the part's own box.
  steps: [
    { title: 'Tell it what you own', dot: [0.9, 0.075],
      what: 'Up to five US stocks or funds, how much you have in them, and how it’s split.',
      why: 'That’s all it needs. Drag a slider and you can see what a different split would have done.' },
    { title: 'The worst it got', dot: [0.39, 0.5],
      what: 'The biggest drop from a high point to the low that followed, in percent and in dollars.',
      why: 'If losing $2,633 of your $10,000 would have made you sell, you’re holding too much risk.' },
    { title: 'A bad day, in dollars', dot: [0.41, 0.5],
      what: 'One day in 20 loses more than $204. When it does, the average loss is $294.',
      why: 'Know this number and a red day stops feeling like an emergency.' },
    { title: 'Do your stocks fall together?', dot: [0.84, 0.5],
      what: '0 means they move separately, 1 means they move as one. Apple, Microsoft and Google sit at 0.35.',
      why: 'Owning five stocks that all drop on the same day isn’t really spreading your risk.' },
    { title: 'You against the market', dot: [0.4, 0.2],
      what: 'The solid line is your portfolio. The dashed one is the S&P 500 over the same days.',
      why: 'If a simple index fund did better with less stress, you’d want to know.' },
    { title: 'The short answer', dot: [0.88, 0.8],
      what: 'How much it swings, the worst fall and a bad day, boiled down to one reading from calm to risky.',
      why: 'Start here if you only have ten seconds.' },
  ],
};

export const ask = {
  heading: 'What else can you ask it?',
  mix: {
    heading: 'Is there a better mix?',
    body: 'It tries 5,000 ways to split the same stocks. Over these three years, dropping Microsoft would have earned more for the risk.',
    best: ['Best for the risk', '26.9%'],
    yours: ['Yours', '21.4%'],
    description: 'Thousands of ways to split the same three stocks, plotted by risk and return. Yours made 21.4% a year; the best for its risk made 26.9%.',
  },
  market: {
    heading: 'Would I have beaten the market?',
    body: 'This time, yes. It also fell further on the way: 26% against 19%.',
    you: ['+78.5%', 'you'],
    benchmark: ['+61.2%', 'S&P 500'],
    description: 'Growth over the same three years: your portfolio up 78.5%, the S&P 500 up 61.2%.',
  },
  day: {
    heading: 'How much can one bad day cost?',
    body: 'Know the number before the day arrives, and it’s easier to sit still.',
    figure: ['−$204', 'or worse, 1\u00a0day in\u00a020'],
    description: 'How often each size of daily gain or loss happened, with the worst five percent of days, losses of $204 or more, in red. The last bar also counts the one day with a gain too large for the axis.',
  },
  closing: 'You can also put two portfolios side by side, look into the companies you own, and save it all as a PDF.',
};

export const method = {
  heading: 'Don’t take our word for it.',
  lead: 'That $204 isn’t a guess. Line up every day of the last three years from worst to best, count 5% of the way in, and you land on a day that lost 2.04%.',
  body: 'Every standard measure in Varense is explained like that, including what it gets wrong. Prices come from Twelve Data and company figures from Finnhub.',
  link: { label: 'Read the full methodology', href: '/methodology' },
};

/** The homepage's title and description, as in index.html. Pages without their own share them. */
export const siteMeta = {
  title: 'Varense: see what a crash would do to your stocks',
  description: 'See what a crash would do to your stocks, before one happens. Plus how bad one day can get, and what next year could look like. Free in beta.',
};

/** /about */
export const about = {
  meta: {
    url: 'https://varense.vercel.app/about',
    title: 'Why I built Varense',
    share: 'Why I built Varense',
    description: 'Everyone worked out what they could make. I wanted to know what they could lose. The story behind Varense, by Aayush Hariharan.',
  },
  heading: 'Everyone worked out what they could make. I wanted to know what they could lose.',
  body: [
    'I kept seeing people get into investing and do the exciting maths first: what it could be worth in five years. Hardly anyone looked at the other side. So I built something that does.',
    'I’m a computer science student specialising in big data and AI, born and raised in the UAE. I also run a growth marketing agency, where I learned that a number is only useful if people understand it. That’s the rule I built Varense on.',
  ],
  name: 'Aayush Hariharan',
  role: 'Built Varense.',
  link: { label: 'Say hello on LinkedIn', href: LINKEDIN },
};

/** The titles and descriptions of /privacy and /terms. Their text is in the page files. */
export const legalMeta = {
  privacy: {
    url: 'https://varense.vercel.app/privacy',
    title: 'Varense Privacy Policy',
    share: 'Varense Privacy Policy',
    description: 'What Varense collects when you visit, sign in, save a portfolio or send feedback, what it’s used for, and how to have it deleted.',
  },
  terms: {
    url: 'https://varense.vercel.app/terms',
    title: 'Varense Terms of Service',
    share: 'Varense Terms of Service',
    description: 'Varense is an educational tool in beta, not financial advice. It comes without a warranty, and your investment decisions are your own.',
  },
};

export const questions = {
  heading: 'Fair questions',
  items: [
    { question: 'Will it tell me what to buy?', answer: 'No. It shows the risk in what you already own or are thinking about. It’s an educational tool, not financial advice.' },
    { question: 'Can it predict the next crash?', answer: 'No, nobody can. It shows what past crashes would have done to your stocks, and a range of what next year could look like.' },
    { question: 'How accurate is it?', answer: 'The crash results use real past prices. The next-year simulations are estimates based on how your stocks have moved, so they can miss something that has never happened before.' },
    { question: 'What if my stock didn’t exist in 2008?', answer: 'It’s left out of that crash and the rest of your portfolio fills its place. We tell you which stock was left out.' },
    { question: 'Which stocks can I use?', answer: 'Up to five US-listed stocks or ETFs at a time.' },
    { question: 'I’m holding for the long term. Do I still need this?', answer: 'Long-term investors still have to sit through the crashes. Knowing how far your mix could fall helps you pick one you can hold on to.' },
    { question: 'I’m new to investing. Will I understand it?', answer: 'Yes. Results are in dollars and plain words, and the main measures each have a short explanation.' },
    { question: 'Do I have to connect my brokerage?', answer: 'Never. You type in up to five US-listed stocks or funds, and that’s all it needs.' },
    { question: 'What happens to the stocks I type in?', answer: 'We don’t link them to you. If you sign in and save a portfolio, we store it with your account so you can open it again, and you can delete it any time.' },
    { question: 'Where do the numbers come from?', answer: 'Past prices come from Twelve Data, and live quotes and company figures from Finnhub.', link: { label: 'The full method is on the methodology page.', href: '/methodology' } as Link },
    { question: 'Is it really free?', answer: 'Yes, everything is free during the beta. Paid plans will come later, and nothing you run now will be billed.' },
  ] as Array<{ question: string; answer: string; link?: Link }>,
};

export const closing = { heading: 'The next crash won’t send a calendar invite.' };
