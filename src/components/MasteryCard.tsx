import { useEffect, useState } from 'react'
import { Panel } from './ui'
import { CheckIcon } from './icons'
import { markMissionDone, recordQuizResult, useProgress } from '../lib/progress'
import { TOPIC_QUIZZES } from '../lib/quizzes'
import { LEARN_ROUTES, PLAYGROUND_ROUTES } from '../routes'
import { href } from '../lib/router'
import './MasteryCard.css'

/**
 * Hands-On Mission (auto-detected live from page state) + 2-question Intuition Quiz.
 * Persists completion in localStorage via src/lib/progress.ts.
 */
export function MasteryCard({
  path,
  missionTitle,
  missionGoal,
  missionDone,
  missionStatus,
}: {
  path: string
  missionTitle: string
  missionGoal: string
  missionDone: boolean
  missionStatus?: string
}) {
  const progress = useProgress()
  const persistedDone = Boolean(progress.missions[path])
  const completed = missionDone || persistedDone
  const questions = TOPIC_QUIZZES[path] ?? []
  const savedQuiz = progress.quizzes[path]

  const [answers, setAnswers] = useState<Record<number, number>>({})

  useEffect(() => {
    if (missionDone && !persistedDone) {
      markMissionDone(path)
    }
  }, [missionDone, persistedDone, path])

  const choose = (qIdx: number, optIdx: number) => {
    if (answers[qIdx] !== undefined) return
    const next = { ...answers, [qIdx]: optIdx }
    setAnswers(next)
    if (Object.keys(next).length === questions.length) {
      const score = questions.reduce((acc, q, i) => acc + (next[i] === q.answer ? 1 : 0), 0)
      recordQuizResult(path, score, questions.length)
    }
  }

  return (
    <div className="mastery-grid">
      <Panel title="Hands-On Mission">
        <div className={`mission-box ${completed ? 'done' : ''}`}>
          <div className="mission-head">
            <span className="mission-title">{missionTitle}</span>
            <span className="mission-badge">
              {completed ? (
                <>
                  <CheckIcon size={12} /> Complete
                </>
              ) : (
                'In progress'
              )}
            </span>
          </div>
          <p className="mission-goal">{missionGoal}</p>
          {missionStatus && <div className="mission-status">{missionStatus}</div>}
        </div>
      </Panel>

      <Panel
        title="Intuition Check"
        actions={
          savedQuiz ? (
            <span className="badge">
              Best: {savedQuiz.score}/{savedQuiz.total}
            </span>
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
                        onClick={() => choose(qi, oi)}
                      >
                        {opt}
                      </button>
                    )
                  })}
                </div>
                {answered && (
                  <div className="quiz-expl">
                    <strong>{picked === q.answer ? 'Correct! ' : 'Not quite — '}</strong>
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
