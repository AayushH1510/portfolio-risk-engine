import { Component } from 'react'

// Catches a render error inside the tab content area so one bad render
// shows a plain fallback instead of unmounting the whole app (which used to
// leave a blank page with no tab bar or sidebar). Wraps <main>'s tab
// content only, so the header, tab bar and sidebar stay on screen.
//
// resetKey: when it changes (App passes the active tab), the boundary clears
// its error and tries rendering again, so moving to another tab recovers
// without a reload. Done in componentDidUpdate rather than by keying the
// boundary, because a key would remount the .fade-up wrapper on every tab
// change and replay its mount animation, which it does not do today.
export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props)
    this.state = { error: null }
  }

  static getDerivedStateFromError(error) {
    return { error }
  }

  componentDidCatch(error, info) {
    console.error('Render error caught by ErrorBoundary:', error, info?.componentStack)
  }

  componentDidUpdate(prevProps) {
    if (this.state.error && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ error: null })
    }
  }

  render() {
    if (!this.state.error) return this.props.children

    return (
      <div role="alert" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%', padding: 24 }}>
        <div style={{
          background: 'var(--surface-card)', border: 'var(--border-default)', borderRadius: 0,
          padding: '16px 20px', maxWidth: 420, width: '100%',
        }}>
          <div style={{
            fontSize: 'var(--text-caption)', fontWeight: 'var(--weight-medium)', textTransform: 'uppercase',
            letterSpacing: 'var(--tracking-caption)', color: 'var(--text-muted)', fontFamily: 'var(--font-primary)',
            marginBottom: 12,
          }}>
            Error
          </div>
          <div style={{ fontSize: 13, color: 'var(--text-secondary)', marginBottom: 16, lineHeight: 1.5 }}>
            Something went wrong. Reload the page.
          </div>
          <button
            className="btn-primary"
            onClick={() => window.location.reload()}
            style={{ width: 'auto' }}
          >
            Reload
          </button>
        </div>
      </div>
    )
  }
}
