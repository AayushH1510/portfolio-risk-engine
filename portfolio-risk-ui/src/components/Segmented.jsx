// One choice out of a few: weight mode, period, chart mode, Learn tier.
export default function Segmented({ label, options, value, onChange, columns, num = false, compact = false }) {
  return (
    <div
      role="group"
      aria-label={label}
      className={`segmented${num ? ' segmented--num' : ''}${compact ? ' segmented--compact' : ''}`}
      style={{ gridTemplateColumns: `repeat(${columns ?? options.length}, ${compact ? 'auto' : 'minmax(0, 1fr)'})` }}
    >
      {options.map(o => (
        <button key={o.value} type="button" aria-pressed={o.value === value} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  )
}
