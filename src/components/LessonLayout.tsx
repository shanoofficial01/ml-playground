import type { ReactNode } from 'react'
import { Panel } from './ui'

/**
 * Standard lesson page: header → [optional Mochi story video] → [visual | controls] → [how it works | formulas].
 */
export function LessonLayout({
  eyebrow = 'Lesson',
  title,
  lede,
  story,
  visual,
  controls,
  how,
  math,
  footer,
}: {
  eyebrow?: string
  title: string
  lede: ReactNode
  /** Interactive Mochi the Cat animated story video. */
  story?: ReactNode
  /** Main visual, usually a <Plot2D/> plus optional <Legend/>. */
  visual: ReactNode
  /** Right-hand column of controls and stats. */
  controls: ReactNode
  /** Plain-language explanation. */
  how: ReactNode
  /** Key formulas (use <InteractiveFormula/>). */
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
      {story}
      <div className="lesson-grid">
        <Panel>{visual}</Panel>
        <Panel title="Controls" className="controls-panel">
          <div className="controls">{controls}</div>
        </Panel>
      </div>
      <div className="theory">
        <Panel title="How it works (in plain English)">{how}</Panel>
        <Panel title="Formula Decoder (Story → Math)">{math}</Panel>
      </div>
      {footer}
    </article>
  )
}
