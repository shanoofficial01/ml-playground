import { useState } from 'react'
import { Panel } from './ui'
import { ResetIcon } from './icons'
import { TOPIC_QUIZZES } from '../lib/quizzes'
import { LEARN_ROUTES, PLAYGROUND_ROUTES } from '../routes'
import { href } from '../lib/router'
import './StoryCheck.css'

/**
 * Pressure-free learning reflection card (NO progress tracker, NO auto-complete badges).
 * Left: "Try This with Mochi" live reactive experiment prompt.
 * Right: 2 fun Mochi-story Brain Check questions with instant explanations.
 */
export function StoryCheck({
  path,
  experimentTitle,
  experimentPrompt,
  liveReaction,
}: {
  path: string
  experimentTitle: string
  experimentPrompt: string
  liveReaction: string
}) {
  const questions = TOPIC_QUIZZES[path] ?? []
  const [answers, setAnswers] = useState<Record<number, number>>({})
  const hasAny = Object.keys(answers).length > 0

  return (
    <div className="sc-grid">
      <Panel title="🐱 Try This with Mochi">
        <div className="sc-exp-box">
          <div className="sc-exp-title">{experimentTitle}</div>
          <p className="sc-exp-prompt">{experimentPrompt}</p>
          <div className="sc-reaction">
            <span aria-hidden="true">💬</span>
            <span>{liveReaction}</span>
          </div>
        </div>
      </Panel>

      <Panel
        title="Quick Brain Check"
        actions={
          hasAny ? (
            <button type="button" className="btn btn-sm btn-ghost" onClick={() => setAnswers({})}>
              <ResetIcon size={13} /> Try again
            </button>
          ) : undefined
        }
      >
        <div className="quiz-list">
          {questions.map((q, qi) => {
            const picked = answers[qi]
            const answered = picked !== undefined
            return (
              <div key={qi} className="quiz-item">
                <p className="quiz-q">
                  {qi + 1}. {q.prompt}
                </p>
                <div className="quiz-opts">
                  {q.options.map((opt, oi) => {
                    let cls = 'quiz-opt'
                    if (answered) {
                      if (oi === q.answer) cls += ' correct'
                      else if (oi === picked) cls += ' wrong'
                    }
                    return (
                      <button
                        key={oi}
                        type="button"
                        id={`quiz-${path.replaceAll('/', '-')}-${qi}-${oi}`}
                        className={cls}
                        disabled={answered}
                        onClick={() => setAnswers((prev) => ({ ...prev, [qi]: oi }))}
                      >
                        {opt}
                      </button>
                    )
                  })}
                </div>
                {answered && (
                  <div className="quiz-expl">
                    <strong>{picked === q.answer ? 'Purr-fect! ' : 'Good try! '}</strong>
                    {q.explanation}
                  </div>
                )}
              </div>
            )
          })}
        </div>
      </Panel>
    </div>
  )
}

/** Sequential Previous / Next lesson navigation footer. */
export function LessonNav({ currentPath }: { currentPath: string }) {
  const ordered = [...LEARN_ROUTES, ...PLAYGROUND_ROUTES]
  const idx = ordered.findIndex((r) => r.path === currentPath)
  const prev = idx > 0 ? ordered[idx - 1] : null
  const next = idx >= 0 && idx < ordered.length - 1 ? ordered[idx + 1] : null

  return (
    <nav className="lesson-nav" aria-label="Lesson navigation">
      {prev && (
        <a href={href(prev.path)} className="lesson-nav-link">
          <span className="lesson-nav-dir">← Previous</span>
          <span className="lesson-nav-title">{prev.title}</span>
        </a>
      )}
      {next && (
        <a href={href(next.path)} className="lesson-nav-link next">
          <span className="lesson-nav-dir">Next →</span>
          <span className="lesson-nav-title">{next.title}</span>
        </a>
      )}
    </nav>
  )
}
