import Figure from '../Figure'

export default function StatsBand({ block }) {
  return (
    <section className="site-section site-section--band" style={{ paddingBlock: 0, borderBottom: '1px solid var(--line-1)' }}>
      <div className="site-wrap site-stats">
        {block.stats.map(stat => (
          <div key={stat.caption} data-reveal>
            <div className="num"><Figure>{stat.figure}</Figure></div>
            <div className="label label-lg">{stat.caption}</div>
          </div>
        ))}
      </div>
    </section>
  )
}
