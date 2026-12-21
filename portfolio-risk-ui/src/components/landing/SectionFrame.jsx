// The section label above a hairline. `index` is optional.
export function SectionLabel({ index, label }) {
  return <div className="label label-lg site-rule">{index ? `${index} - ${label}` : label}</div>
}

// The two-column frame six blocks share: the label on the left, content on the right.
export default function SectionFrame({ index, label, children }) {
  return (
    <div className="site-frame site-wrap">
      <SectionLabel index={index} label={label} />
      <div>{children}</div>
    </div>
  )
}
