import katex from 'katex'
import { useMemo, useState } from 'react'
import './InteractiveFormula.css'

export type FormulaTone = 'a' | 'b' | 'c' | 'd' | 'ink'

export interface FormulaToken {
  id: string
  tex: string
  /** Plain-English / Mochi story label shown inside the chip in Story mode. */
  story?: string
  /** Real textbook ML name shown as a pill inside the inspector card. */
  mlTerm?: string
  label?: string
  meaning?: string
  value?: string
  tone?: FormulaTone
  interactive?: boolean
}

function renderTex(tex: string, displayMode = false): string {
  return katex.renderToString(tex, { displayMode, throwOnError: false, strict: false })
}

function readableOp(tex: string): string {
  return tex
    .replaceAll('\\cdot', '×')
    .replaceAll('\\times', '×')
    .replaceAll('\\div', '÷')
    .replaceAll('\\quad', ' ')
    .replaceAll('\\;', ' ')
    .replaceAll('\\,', ' ')
    .replaceAll('\\arg\\max_c', 'biggest vote among')
    .replaceAll('= \\arg\\max_c', '= biggest vote')
    .replaceAll('= \\lfloor(', '= round down (')
    .replaceAll(')/s\\rfloor + 1', ') ÷ step + 1')
    .replaceAll('-', '−')
    .replace(/\\[a-zA-Z]+/g, '')
    .trim()
}

/**
 * Story-first interactive formula block.
 * Opens in plain-English "Story" words when tokens provide `story`,
 * and flips with one click to real KaTeX "Math" symbols and "Live numbers".
 */
export function InteractiveFormula({
  title = 'Formula Decoder',
  tokens,
  substitutedTex,
  defaultActiveId,
  defaultShowLive = false,
  defaultMode,
  caption,
}: {
  title?: string
  tokens: FormulaToken[]
  substitutedTex?: string
  defaultActiveId?: string
  defaultShowLive?: boolean
  defaultMode?: 'story' | 'math'
  caption?: string
}) {
  const hasStory = useMemo(() => tokens.some((t) => Boolean(t.story)), [tokens])
  const [mode, setMode] = useState<'story' | 'math'>(defaultMode ?? (hasStory ? 'story' : 'math'))

  const interactiveTokens = useMemo(
    () => tokens.filter((t) => (t.interactive ?? Boolean(t.label || t.meaning || t.story))),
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
          <div className="if-head-actions">
            {hasStory && (
              <div className="if-mode-tabs" role="group" aria-label="Formula view mode">
                <button
                  type="button"
                  className={`if-mode-btn ${mode === 'story' ? 'on' : ''}`}
                  onClick={() => setMode('story')}
                >
                  🐱 Story
                </button>
                <button
                  type="button"
                  className={`if-mode-btn ${mode === 'math' ? 'on' : ''}`}
                  onClick={() => setMode('math')}
                >
                  ∑ Math
                </button>
              </div>
            )}
            {substitutedTex && (
              <button
                type="button"
                className={`if-live-btn ${showLive ? 'on' : ''}`}
                onClick={() => setShowLive((s) => !s)}
              >
                {showLive ? 'Hide numbers' : 'Live numbers'}
              </button>
            )}
          </div>
        </div>

        <div className={`if-eq ${active ? 'has-active' : ''}`}>
          {tokens.map((tok) => {
            const isInteractive = tok.interactive ?? Boolean(tok.label || tok.meaning || tok.story)
            if (!isInteractive) {
              if (mode === 'story') {
                return (
                  <span key={tok.id} className="if-static if-static-story">
                    {tok.story ?? readableOp(tok.tex)}
                  </span>
                )
              }
              return (
                <span
                  key={tok.id}
                  className="if-static"
                  dangerouslySetInnerHTML={{ __html: renderTex(tok.tex, false) }}
                />
              )
            }
            const tone = tok.tone ?? 'b'
            const isActive = tok.id === resolvedActiveId
            if (mode === 'story' && tok.story) {
              return (
                <button
                  key={tok.id}
                  type="button"
                  className={`if-tok if-story-chip if-tone-${tone} ${isActive ? 'active' : ''}`}
                  aria-pressed={isActive}
                  onMouseEnter={() => setActiveId(tok.id)}
                  onFocus={() => setActiveId(tok.id)}
                  onClick={() => setActiveId(tok.id)}
                >
                  {tok.story}
                </button>
              )
            }
            return (
              <button
                key={tok.id}
                type="button"
                className={`if-tok if-tone-${tone} ${isActive ? 'active' : ''}`}
                aria-pressed={isActive}
                onMouseEnter={() => setActiveId(tok.id)}
                onFocus={() => setActiveId(tok.id)}
                onClick={() => setActiveId(tok.id)}
                dangerouslySetInnerHTML={{ __html: renderTex(tok.tex, false) }}
              />
            )
          })}
        </div>

        {showLive && subHtml && (
          <div className="if-sub">
            <div className="if-sub-tag">With your real numbers plugged in right now</div>
            <div dangerouslySetInnerHTML={{ __html: subHtml }} />
          </div>
        )}

        {active && (
          <div className="if-card">
            <div className="if-card-top">
              <span className={`if-dot if-dot-${active.tone ?? 'b'}`} />
              <span className="if-label">{active.label ?? active.story}</span>
              {active.mlTerm && <span className="if-ml-term">ML word: {active.mlTerm}</span>}
              {active.value !== undefined && active.value !== '' && (
                <span className="if-value">{active.value}</span>
              )}
              {interactiveTokens.length > 1 && (
                <span className="if-step-btns">
                  <button type="button" className="if-step-btn" onClick={() => step(-1)} aria-label="Previous part">
                    ← Prev
                  </button>
                  <button type="button" className="if-step-btn" onClick={() => step(1)} aria-label="Next part">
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
