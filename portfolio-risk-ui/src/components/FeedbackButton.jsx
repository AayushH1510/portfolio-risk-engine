// Requires the `feedback` table — run supabase-feedback-table.sql (project
// root) once in the Supabase SQL editor before this will work.

import { useState, useEffect, useRef } from 'react'
import { createPortal } from 'react-dom'
import { supabase } from '../lib/supabase'
import useOverlay from '../hooks/useOverlay'
import { ChatIcon, CheckIcon, CloseIcon } from './Icons'

const TYPES = ['Bug', 'Confusing', 'Suggestion', 'Other']

export default function FeedbackButton({ user }) {
  const [open, setOpen]         = useState(false)
  const [type, setType]         = useState('Suggestion')
  const [message, setMessage]   = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [submitted, setSubmitted]   = useState(false)
  const [error, setError]       = useState(null)

  // The footer slot (App.jsx, #footer-feedback-slot) is rendered by a
  // sibling tree, not a child of this component, so its node isn't known
  // until after mount — same reason Dashboard's own portal target is read
  // via a ref rather than assumed to exist during the first render.
  const [footerSlot, setFooterSlot] = useState(null)
  useEffect(() => {
    setFooterSlot(document.getElementById('footer-feedback-slot'))
  }, [])

  const dialogRef = useRef(null)
  const reset = () => {
    setOpen(false)
    setType('Suggestion')
    setMessage('')
    setSubmitted(false)
    setError(null)
  }
  useOverlay(open, dialogRef, reset)

  const handleSubmit = async () => {
    if (!message.trim()) return
    setSubmitting(true)
    setError(null)

    const { error: insertError } = await supabase.from('feedback').insert({
      user_id: user?.id ?? null,
      type,
      message: message.trim(),
      page: window.location.pathname,
    })

    setSubmitting(false)

    if (insertError) {
      setError('Could not send feedback - please try again.')
      return
    }

    setSubmitted(true)
    setTimeout(reset, 1800)
  }

  return (
    <>
      {/* Phone: an icon in the header. Not a floating bubble, which would sit
          on top of whatever the tab renders in that corner. */}
      <button type="button" className="header-feedback-btn" onClick={() => setOpen(true)} aria-label="Send feedback">
        <ChatIcon size={18} stroke={1.5} />
      </button>

      {/* Desktop's home for the same trigger — a plain text link beside
          Privacy/Terms (.footer-feedback-link, index.css), portaled into
          App.jsx's footer since this component itself mounts in the
          header. CSS shows exactly one of the two triggers at a time;
          this one only renders once the slot exists (post-mount), so
          there's nothing to portal into on the very first paint — the
          header icon (or, at desktop widths, nothing yet) is what's
          visible for that one frame, never a broken portal. */}
      {footerSlot && createPortal(
        <button className="footer-feedback-link" onClick={() => setOpen(true)}>
          Feedback
        </button>,
        footerSlot
      )}

      {open && (
        <div className="dialog-backdrop" onClick={reset}>
          <div
            ref={dialogRef}
            className="dialog"
            role="dialog"
            aria-modal="true"
            aria-label="Send feedback"
            onClick={e => e.stopPropagation()}
            style={{ width: 'min(340px, 100%)', margin: 'auto 0 0 auto', display: 'flex', flexDirection: 'column', gap: 14 }}
          >
            {submitted ? (
              <div role="status" style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <CheckIcon size={18} stroke={1.5} />
                <span className="heading">Thanks, got it</span>
              </div>
            ) : (
              <>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <div className="heading">Send feedback</div>
                  <button type="button" className="btn-icon" onClick={reset} aria-label="Close"><CloseIcon size={12} /></button>
                </div>
                <div className="field">
                  <label className="label" htmlFor="feedback-message">Your feedback</label>
                  <textarea
                    id="feedback-message"
                    value={message}
                    onChange={e => setMessage(e.target.value)}
                    placeholder="What's working, what's confusing, what's broken?"
                    rows={4}
                    style={{ display: 'block', resize: 'vertical' }}
                  />
                </div>
                <div className="field">
                  <label className="label" htmlFor="feedback-type">Type of feedback</label>
                  <select id="feedback-type" value={type} onChange={e => setType(e.target.value)}>
                    {TYPES.map(t => <option key={t} value={t}>{t}</option>)}
                  </select>
                </div>
                {error && <div role="alert" className="notice">{error}</div>}
                <button type="button" className="btn-primary" onClick={handleSubmit} disabled={submitting || !message.trim()}>
                  {submitting ? 'Sending…' : 'Submit'}
                </button>
              </>
            )}
          </div>
        </div>
      )}
    </>
  )
}
