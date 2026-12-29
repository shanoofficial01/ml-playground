import katex from 'katex'
import { useMemo, useState } from 'react'
import './InteractiveFormula.css'

export type FormulaTone = 'a' | 'b' | 'c' | 'd' | 'ink'

export interface FormulaToken {
  id: string
  tex: string
  label?: string
  meaning?: string
  value?: string
  tone?: FormulaTone
  interactive?: boolean
}

function renderTex(tex: string, displayMode = false): string {
  return katex.renderToString(tex, { displayMode, throwOnError: false, strict: false })
}

/**
 * Color-coded interactive formula block.
 * Hover or click any highlighted symbol to inspect its meaning and live value,
 * step through terms left-to-right, or toggle live substituted numbers.
 */
export function InteractiveFormula({
  title = 'Interactive Formula — click any colored symbol',
  tokens,
  substitutedTex,
  defaultActiveId,
  defaultShowLive = false,
  caption,
}: {
  title?: string
  tokens: FormulaToken[]
  substitutedTex?: string
  defaultActiveId?: string
  defaultShowLive?: boolean
  caption?: string
}) {
  const interactiveTokens = useMemo(
    () => tokens.filter((t) => (t.interactive ?? Boolean(t.label || t.meaning))),
    [tokens],
  )
  const [activeId, setActiveId] = useState<string>(defaultActiveId ?? interactiveTokens[0]?.id ?? '')
  const [showLive, setShowLive] = useState(defaultShowLive)

  const resolvedActiveId = interactiveTokens.some((t) => t.id === activeId)
    ? activeId
    : (interactiveTokens[0]?.id ?? '')
  const activeIdx = interactiveTokens.findIndex((t) => t.id === resolvedActiveId)
  const active = activeIdx >= 0 ? interactiveTokens[activeIdx] : null

  const subHtml = useMemo(
    () => (substitutedTex ? renderTex(substitutedTex, true) : null),
    [substitutedTex],
  )

  const step = (delta: number) => {
    if (!interactiveTokens.length) return
    const next = (activeIdx + delta + interactiveTokens.length) % interactiveTokens.length
    setActiveId(interactiveTokens[next].id)
  }

  return (
    <>
      <div className="if-wrap">
        <div className="if-head">
          <span className="if-title">{title}</span>
          {substitutedTex && (
            <button
              type="button"
              className={`if-live-btn ${showLive ? 'on' : ''}`}
              onClick={() => setShowLive((s) => !s)}
            >
              {showLive ? 'Hide live numbers' : 'Show live numbers'}
            </button>
          )}
        </div>

        <div className={`if-eq ${active ? 'has-active' : ''}`}>
          {tokens.map((tok) => {
            const isInteractive = tok.interactive ?? Boolean(tok.label || tok.meaning)
            const html = renderTex(tok.tex, false)
            if (!isInteractive) {
              return (
                <span
                  key={tok.id}
                  className="if-static"
                  dangerouslySetInnerHTML={{ __html: html }}
                />
              )
            }
            const tone = tok.tone ?? 'b'
            const isActive = tok.id === resolvedActiveId
            return (
              <button
                key={tok.id}
                type="button"
                className={`if-tok if-tone-${tone} ${isActive ? 'active' : ''}`}
                aria-pressed={isActive}
                onMouseEnter={() => setActiveId(tok.id)}
                onFocus={() => setActiveId(tok.id)}
                onClick={() => setActiveId(tok.id)}
                dangerouslySetInnerHTML={{ __html: html }}
              />
            )
          })}
        </div>

        {showLive && subHtml && (
          <div className="if-sub">
            <div className="if-sub-tag">Live values plugged in</div>
            <div dangerouslySetInnerHTML={{ __html: subHtml }} />
          </div>
        )}

        {active && (
          <div className="if-card">
            <div className="if-card-top">
              <span className={`if-dot if-dot-${active.tone ?? 'b'}`} />
              <span className="if-label">{active.label}</span>
              {active.value !== undefined && active.value !== '' && (
                <span className="if-value">{active.value}</span>
              )}
              {interactiveTokens.length > 1 && (
                <span className="if-step-btns">
                  <button type="button" className="if-step-btn" onClick={() => step(-1)} aria-label="Previous term">
                    ← Prev
                  </button>
                  <button type="button" className="if-step-btn" onClick={() => step(1)} aria-label="Next term">
                    Next →
                  </button>
                </span>
              )}
            </div>
            {active.meaning && <div className="if-meaning">{active.meaning}</div>}
          </div>
        )}
      </div>
      {caption && <p className="if-caption">{caption}</p>}
    </>
  )
}
