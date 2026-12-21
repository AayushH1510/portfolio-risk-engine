import { useState } from 'react'
import { COMPACT_VIEWPORT_QUERY } from '../lib/breakpoints'
import { ChevronIcon } from './Icons'

const TONES = { good: 'accent', warning: 'caution', bad: 'loss' }

// `priority` adds a collapse toggle. 'secondary' starts collapsed on a phone
// (read once at mount, so rotating the phone never fights a manual toggle);
// 'primary' always starts open. Without it the box is simply always open.
// `text` is HTML built by the app, never user input.
// `reserve` holds room for a text of about that many characters while the real
// one is loading, so the page under the box stays put when it arrives.
export default function InsightBox({ label, text, tone = 'neutral', priority, reserve = 0 }) {
  const collapsible = priority === 'primary' || priority === 'secondary'
  const [collapsed, setCollapsed] = useState(
    () => priority === 'secondary' && typeof window !== 'undefined' && window.matchMedia(COMPACT_VIEWPORT_QUERY).matches
  )

  return (
    <div className="insight" data-tone={TONES[tone]}>
      <div className="insight-head">
        <div className="label">{label}</div>
        {collapsible && (
          <button
            type="button"
            className="insight-toggle-btn"
            onClick={() => setCollapsed(v => !v)}
            aria-expanded={!collapsed}
            aria-label={collapsed ? 'Expand explanation' : 'Collapse explanation'}
          >
            <ChevronIcon size={12} style={{ transform: collapsed ? undefined : 'rotate(180deg)' }} />
          </button>
        )}
      </div>
      {!collapsed && (reserve
        ? <div className="insight-body note-swap"><p>{text}</p><p aria-hidden="true" style={{ visibility: 'hidden' }}>{'words '.repeat(reserve / 6)}</p></div>
        : <div className="insight-body" dangerouslySetInnerHTML={{ __html: text }} />)}
    </div>
  )
}
