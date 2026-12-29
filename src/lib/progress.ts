import { useEffect, useState } from 'react'

export interface QuizScore {
  score: number
  total: number
}

export interface ProgressState {
  missions: Record<string, boolean>
  quizzes: Record<string, QuizScore>
}

const STORAGE_KEY = 'ml-playground:progress:v1'
const EVENT_NAME = 'ml-progress-changed'

const EMPTY_STATE: ProgressState = { missions: {}, quizzes: {} }

export function readProgress(): ProgressState {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return EMPTY_STATE
    const parsed = JSON.parse(raw) as Partial<ProgressState>
    return {
      missions: parsed.missions && typeof parsed.missions === 'object' ? parsed.missions : {},
      quizzes: parsed.quizzes && typeof parsed.quizzes === 'object' ? parsed.quizzes : {},
    }
  } catch {
    return EMPTY_STATE
  }
}

function writeProgress(state: ProgressState) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state))
  } catch {
    // Ignore storage quota errors
  }
  window.dispatchEvent(new CustomEvent(EVENT_NAME))
}

export function markMissionDone(routePath: string) {
  const cur = readProgress()
  if (cur.missions[routePath]) return
  writeProgress({
    ...cur,
    missions: { ...cur.missions, [routePath]: true },
  })
}

export function recordQuizResult(routePath: string, score: number, total: number) {
  const cur = readProgress()
  const prev = cur.quizzes[routePath]
  if (prev && prev.score >= score && prev.total === total) return
  writeProgress({
    ...cur,
    quizzes: { ...cur.quizzes, [routePath]: { score, total } },
  })
}

export function resetProgress() {
  writeProgress(EMPTY_STATE)
}

export function isTopicMastered(state: ProgressState, routePath: string): boolean {
  if (state.missions[routePath]) return true
  const q = state.quizzes[routePath]
  return Boolean(q && q.total > 0 && q.score === q.total)
}

export function useProgress(): ProgressState {
  const [state, setState] = useState<ProgressState>(readProgress)

  useEffect(() => {
    const sync = () => setState(readProgress())
    window.addEventListener(EVENT_NAME, sync)
    window.addEventListener('storage', sync)
    return () => {
      window.removeEventListener(EVENT_NAME, sync)
      window.removeEventListener('storage', sync)
    }
  }, [])

  return state
}
