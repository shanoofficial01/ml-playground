import { useEffect, useRef, useState } from 'react'
import { PauseIcon, PlayIcon, ResetIcon } from './icons'
import { STORY_META, renderCatScene, type StoryTopic } from '../lib/cat/scenes'
import './CatStoryPlayer.css'

const DURATION_MS = 12000

/**
 * Interactive animated "story video" starring Mochi the Cat.
 * Plays smoothly in a 3-chapter loop, lets learners pause/scrub/jump chapters/change speed,
 * and responds live to the active lesson's sliders via `live`.
 */
export function CatStoryPlayer({
  topic,
  live = {},
  liveBadge,
}: {
  topic: StoryTopic
  live?: Record<string, number | string | boolean>
  liveBadge?: string
}) {
  const meta = STORY_META[topic]
  const [collapsed, setCollapsed] = useState(false)
  const [playing, setPlaying] = useState(() => !window.matchMedia('(prefers-reduced-motion: reduce)').matches)
  const [speed, setSpeed] = useState<0.5 | 1 | 1.5>(1)
  const [progress, setProgress] = useState(0)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const liveRef = useRef(live)
  liveRef.current = live

  const tRef = useRef(0)
  useEffect(() => {
    tRef.current = progress
  }, [progress])

  useEffect(() => {
    if (!playing || collapsed) return
    let raf = 0
    let last = performance.now()
    const tick = (now: number) => {
      const dt = now - last
      last = now
      const next = (tRef.current + (dt * speed) / DURATION_MS) % 1
      tRef.current = next
      setProgress(next)
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing, speed, collapsed])

  useEffect(() => {
    if (collapsed) return
    const c = canvasRef.current
    if (!c) return
    const W = 720
    const H = 260
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    if (c.width !== W * dpr || c.height !== H * dpr) {
      c.width = W * dpr
      c.height = H * dpr
    }
    const ctx = c.getContext('2d')!
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    renderCatScene(ctx, W, H, topic, progress, liveRef.current)
  }, [topic, progress, collapsed, live])

  const activeChapter =
    meta.chapters.find((ch) => progress >= ch.start && progress < ch.end) ??
    meta.chapters[meta.chapters.length - 1]

  return (
    <section className="csp-card" aria-label={`Mochi story animation: ${meta.title}`}>
      <div className="csp-head">
        <div className="csp-title">
          <span aria-hidden="true">🎬</span>
          <span>Mochi’s Story: {meta.title}</span>
          {liveBadge && <span className="badge">{liveBadge}</span>}
        </div>
        <button
          type="button"
          className="btn btn-sm btn-ghost"
          onClick={() => setCollapsed((c) => !c)}
        >
          {collapsed ? 'Show story video' : 'Hide video'}
        </button>
      </div>

      {!collapsed && (
        <>
          <div className="csp-stage">
            <canvas ref={canvasRef} className="csp-canvas" width={720} height={260} />
          </div>
          <div className="csp-caption">
            <strong>{activeChapter.title}:</strong>
            {activeChapter.caption}
          </div>
          <div className="csp-controls">
            <button
              type="button"
              className="btn btn-sm btn-primary"
              id={`story-play-${topic}`}
              onClick={() => setPlaying((p) => !p)}
            >
              {playing ? <PauseIcon size={13} /> : <PlayIcon size={13} />} {playing ? 'Pause' : 'Play'}
            </button>
            <button
              type="button"
              className="btn btn-sm btn-ghost"
              title="Replay from start"
              onClick={() => {
                tRef.current = 0
                setProgress(0)
                setPlaying(true)
              }}
            >
              <ResetIcon size={13} />
            </button>
            <div className="csp-chapters">
              {meta.chapters.map((ch) => {
                const on = ch.title === activeChapter.title
                return (
                  <button
                    key={ch.title}
                    type="button"
                    className={`csp-chap-btn ${on ? 'on' : ''}`}
                    onClick={() => {
                      tRef.current = ch.start + 0.01
                      setProgress(ch.start + 0.01)
                    }}
                  >
                    {ch.title}
                  </button>
                )
              })}
            </div>
            <input
              type="range"
              aria-label="Story timeline"
              className="csp-scrub"
              min={0}
              max={1}
              step={0.005}
              value={progress}
              style={{ ['--fill' as string]: `${progress * 100}%` }}
              onChange={(e) => {
                const val = Number(e.target.value)
                tRef.current = val
                setProgress(val)
              }}
            />
            <button
              type="button"
              className="btn btn-sm"
              title="Playback speed"
              onClick={() => setSpeed((s) => (s === 0.5 ? 1 : s === 1 ? 1.5 : 0.5))}
            >
              {speed}×
            </button>
          </div>
        </>
      )}
    </section>
  )
}
