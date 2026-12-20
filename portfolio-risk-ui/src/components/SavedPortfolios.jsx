import { useState } from 'react'
import { fmtDate } from '../lib/format'
import { ChevronIcon, CloseIcon } from './Icons'

export default function SavedPortfolios({
  portfolios,
  onLoad,
  onDelete,
  onSave,
  currentTickers,
  currentWeights,
  currentPeriod,
  currentPortfolioValue,
}) {
  const [expanded, setExpanded]   = useState(true)
  const [saveName, setSaveName]   = useState('')
  const [saving, setSaving]       = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(null)

  const handleSave = () => {
    if (!saveName.trim()) return
    onSave({
      name:           saveName,
      tickers:        currentTickers,
      weights:        currentWeights,
      period:         currentPeriod,
      portfolioValue: currentPortfolioValue,
    })
    setSaveName('')
    setSaving(false)
  }

  return (
    <section className="sidebar-section" style={{ gap: 10 }}>
      <button
        type="button"
        className="section-toggle"
        onClick={() => setExpanded(v => !v)}
        aria-expanded={expanded}
      >
        <span className="label">Saved portfolios{portfolios.length > 0 && ` (${portfolios.length})`}</span>
        <ChevronIcon size={12} stroke={1.5} style={{ transform: expanded ? 'rotate(180deg)' : undefined }} />
      </button>

      {expanded && (
        <>
          {!saving ? (
            <button type="button" className="btn-dashed" onClick={() => setSaving(true)}>
              + Save current portfolio
            </button>
          ) : (
            <div className="field">
              <input
                autoFocus
                aria-label="Portfolio name"
                value={saveName}
                onChange={e => setSaveName(e.target.value)}
                onKeyDown={e => { if (e.key === 'Enter') handleSave(); if (e.key === 'Escape') setSaving(false) }}
                placeholder="Portfolio name"
              />
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                <button type="button" className="btn-outline btn-sm" onClick={handleSave} disabled={!saveName.trim()}>Save</button>
                <button type="button" className="btn-quiet btn-sm" onClick={() => setSaving(false)}>Cancel</button>
              </div>
            </div>
          )}

          {portfolios.length === 0 && !saving && (
            <div className="field-hint">No saved portfolios yet</div>
          )}

          {portfolios.map(p => (
            <div key={p.id} className="saved-portfolio">
              <button type="button" className="saved-portfolio-load" onClick={() => onLoad(p)}>
                <div className="label-line" style={{ fontSize: 13, color: 'var(--text-1)' }} title={p.name}>{p.name}</div>
                <div className="num label-line" style={{ marginTop: 2, fontSize: 11, color: 'var(--text-3)' }} title={p.tickers.join(', ')}>
                  {p.tickers.join(', ')} · {p.period}
                </div>
                <div className="field-hint num">{fmtDate(p.savedAt ?? p.created_at)}</div>
              </button>

              {confirmDelete === p.id ? (
                <div style={{ display: 'grid', gap: 4 }}>
                  <button type="button" className="btn-quiet btn-sm" style={{ color: 'var(--loss)' }} onClick={() => { onDelete(p.id); setConfirmDelete(null) }}>Delete</button>
                  <button type="button" className="btn-quiet btn-sm" onClick={() => setConfirmDelete(null)}>Keep</button>
                </div>
              ) : (
                <button type="button" className="btn-icon" aria-label={`Delete ${p.name}`} onClick={() => setConfirmDelete(p.id)}>
                  <CloseIcon size={10} />
                </button>
              )}
            </div>
          ))}
        </>
      )}
    </section>
  )
}
