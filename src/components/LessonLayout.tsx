import type { ReactNode } from 'react'
import { Panel } from './ui'

/**
 * Standard lesson page: header → [visual | controls] → [how it works | the math].
 * Every algorithm lesson uses this so the app feels consistent.
 */
export function LessonLayout({
  eyebrow = 'Lesson',
  title,
  lede,
  visual,
  controls,
  how,
  math,
  footer,
}: {
  eyebrow?: string
  title: string
  lede: ReactNode
  /** Main visual, usually a <Plot2D/> plus optional <Legend/>. */
  visual: ReactNode
  /** Right-hand column of controls and stats. */
  controls: ReactNode
  /** Plain-language explanation. */
  how: ReactNode
  /** Key formulas (use <Formula/>). */
  math: ReactNode
  footer?: ReactNode
}) {
  return (
    <article className="page">
      <header className="page-head">
        <div className="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        <p className="lede">{lede}</p>
      </header>
      <div className="lesson-grid">
        <Panel>{visual}</Panel>
        <Panel title="Controls" className="controls-panel">
          <div className="controls">{controls}</div>
        </Panel>
      </div>
      <div className="theory">
        <Panel title="How it works">{how}</Panel>
        <Panel title="The math">{math}</Panel>
      </div>
      {footer}
    </article>
  )
}
