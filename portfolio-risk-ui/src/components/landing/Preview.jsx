import { SAMPLE_CAPTION } from '../../content/sampleData'

// A picture of the app built from its own components. `inert` keeps the buttons
// and fields inside out of the tab order and away from screen readers, which get
// `description` instead.
export default function Preview({ description, caption = SAMPLE_CAPTION, children }) {
  return (
    <figure>
      <p className="visually-hidden">{description}</p>
      <div className="preview-body" inert="" aria-hidden="true">{children}</div>
      <figcaption className="preview-caption">{caption}</figcaption>
    </figure>
  )
}
