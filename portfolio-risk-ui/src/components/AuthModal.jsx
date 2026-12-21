import { useRef, useState } from 'react'
import useOverlay from '../hooks/useOverlay'
import Logo from './Logo'
import { CloseIcon } from './Icons'

export default function AuthModal({ onSignInGoogle, onSignInEmail, onSignUpEmail, onClose }) {
  const [mode, setMode]       = useState('signin') // signin | signup
  const [email, setEmail]     = useState('')
  const [password, setPassword] = useState('')
  const [error, setError]     = useState(null)
  const [loading, setLoading] = useState(false)
  const [sent, setSent]       = useState(false)

  const handleSubmit = async (e) => {
    e.preventDefault()
    setLoading(true)
    setError(null)
    const err = mode === 'signin'
      ? await onSignInEmail(email, password)
      : await onSignUpEmail(email, password)
    setLoading(false)
    if (err) setError(err.message)
    else if (mode === 'signup') setSent(true)
    else onClose()
  }

  // Escape to close, Tab kept inside, focus returned to the opener.
  const dialogRef = useRef(null)
  useOverlay(true, dialogRef, onClose)

  return (
    <div className="dialog-backdrop" onClick={onClose}>
      <div
        ref={dialogRef}
        className="dialog"
        role="dialog"
        aria-modal="true"
        aria-label={mode === 'signin' ? 'Sign in' : 'Create account'}
        onClick={e => e.stopPropagation()}
        style={{ width: 'min(360px, 100%)', margin: 'auto' }}
      >
        <div style={{ marginBottom: 20 }}>
          <div className="dialog-head">
            <Logo variant="mark" size={20} />
            <span className="heading">Varense</span>
            <button type="button" className="btn-icon" onClick={onClose} aria-label="Close" style={{ marginLeft: 'auto' }}><CloseIcon size={12} /></button>
          </div>
          <div style={{ fontSize: 13, color: 'var(--text-3)', marginTop: 6 }}>{mode === 'signin' ? 'Sign in to your account' : 'Create your account'}</div>
        </div>

        {sent ? (
          <div role="status">
            <div className="heading" style={{ marginBottom: 8 }}>Check your email</div>
            <div style={{ fontSize: 13, color: 'var(--text-2)', lineHeight: 1.6, overflowWrap: 'anywhere' }}>
              We sent a confirmation link to <span style={{ color: 'var(--text-1)' }}>{email}</span>. Click it to activate your account.
            </div>
          </div>
        ) : (
          <>
            {/* Google */}
            <button type="button" className="btn-quiet" data-autofocus onClick={onSignInGoogle} style={{ width: '100%', marginBottom: 16 }}>
              <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
                <path fill="#4285F4" d="M17.64 9.2c0-.637-.057-1.251-.164-1.84H9v3.481h4.844c-.209 1.125-.843 2.078-1.796 2.717v2.258h2.908c1.702-1.567 2.684-3.875 2.684-6.615z"/>
                <path fill="#34A853" d="M9 18c2.43 0 4.467-.806 5.956-2.18l-2.908-2.259c-.806.54-1.837.86-3.048.86-2.344 0-4.328-1.584-5.036-3.711H.957v2.332A8.997 8.997 0 0 0 9 18z"/>
                <path fill="#FBBC05" d="M3.964 10.71A5.41 5.41 0 0 1 3.682 9c0-.593.102-1.17.282-1.71V4.958H.957A8.996 8.996 0 0 0 0 9c0 1.452.348 2.827.957 4.042l3.007-2.332z"/>
                <path fill="#EA4335" d="M9 3.58c1.321 0 2.508.454 3.44 1.345l2.582-2.58C13.463.891 11.426 0 9 0A8.997 8.997 0 0 0 .957 4.958L3.964 7.29C4.672 5.163 6.656 3.58 9 3.58z"/>
              </svg>
              Continue with Google
            </button>

            {/* Divider */}
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 16 }}>
              <div style={{ flex: 1, height: 1, background: 'var(--line-2)' }}/>
              <span style={{ fontSize: 12, color: 'var(--text-3)' }}>or</span>
              <div style={{ flex: 1, height: 1, background: 'var(--line-2)' }}/>
            </div>

            {/* Email + password. noValidate: Supabase's own message is shown instead. */}
            <form className="dialog-form" noValidate onSubmit={handleSubmit}>
              <div className="field">
                <label className="label" htmlFor="auth-email">Email address</label>
                <input id="auth-email" type="email" autoComplete="email" value={email} onChange={e => setEmail(e.target.value)} />
              </div>
              <div className="field">
                <label className="label" htmlFor="auth-password">Password</label>
                <input id="auth-password" type="password" autoComplete={mode === 'signin' ? 'current-password' : 'new-password'} value={password} onChange={e => setPassword(e.target.value)} />
              </div>

              {error && <div role="alert" className="notice">{error}</div>}

              <button type="submit" disabled={loading || !email || !password} className="btn-primary">
                {loading ? 'Please wait…' : mode === 'signin' ? 'Sign in' : 'Create account'}
              </button>
            </form>

            <div style={{ marginTop: 14, textAlign: 'center', fontSize: 12, color: 'var(--text-3)' }}>
              {mode === 'signin' ? "Don't have an account? " : 'Already have an account? '}
              <button type="button" className="btn-text" onClick={() => { setMode(mode === 'signin' ? 'signup' : 'signin'); setError(null) }}>
                {mode === 'signin' ? 'Sign up' : 'Sign in'}
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  )
}