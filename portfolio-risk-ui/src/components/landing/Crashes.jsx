import { useState } from 'react'
import { crashes } from '../../content/landing'
import crash from '../../content/home/crashes.json'
import { fmtMoneyFull } from '../../lib/format'
import Figure from '../Figure'

export default function Crashes() {
  const [amount, setAmount] = useState(10000)
  return (
    <section id="crashes" className="site-section">
      <div className="site-wrap">
        <div className="home-split">
          <h2 className="type-displayM">{crashes.heading}</h2>
          <div className="home-amount">
            <div><label htmlFor="home-amount">{crashes.amountLabel}</label><output htmlFor="home-amount" className="num"><Figure>{fmtMoneyFull(amount)}</Figure></output></div>
            <input id="home-amount" type="range" min="1000" max="100000" step="1000" value={amount} onChange={e => setAmount(Number(e.target.value))} aria-valuetext={fmtMoneyFull(amount)} />
          </div>
        </div>
        <p className="home-body home-crashes-intro">{crashes.body}</p>
        <ul className="home-crash-rows">
          {crashes.rows.map((row, i) => {
            const loss = -crash.losses[i]
            return (
              <li key={row.name}>
                <div><h3 className="type-headingM">{row.name}</h3><p>{row.when}</p></div>
                <div className="home-loss-bar" aria-hidden="true"><span style={{ flexGrow: 1 - loss }} /><span style={{ flexGrow: loss }} /></div>
                <div className="home-loss"><div className="num"><Figure>{fmtMoneyFull(-Math.round(amount * loss))}</Figure></div><p>{row.back}</p></div>
              </li>
            )
          })}
        </ul>
        <p className="home-crashes-end">{crashes.closing}</p>
      </div>
    </section>
  )
}
