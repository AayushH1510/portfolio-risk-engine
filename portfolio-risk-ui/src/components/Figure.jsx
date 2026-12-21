// A figure set at a large size (hero and metric values, landing statistics).
// Azeret Mono gives "." and "," a full digit's width, which reads as a gap from
// about 20px up, so each separator is pulled in by .figure-sep (index.css).
// Table and other small figures stay plain text: there the equal widths are what
// lines the decimal points up.
export default function Figure({ children }) {
  if (typeof children !== 'string') return children
  return children.split(/([.,])/).map((part, i) =>
    (i % 2 ? <span key={i} className="figure-sep">{part}</span> : part))
}
