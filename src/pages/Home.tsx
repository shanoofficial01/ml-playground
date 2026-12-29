import { useEffect, useRef } from 'react'
import { LEARN_ROUTES, PLAYGROUND_ROUTES } from '../routes'
import { href } from '../lib/router'
import { isTopicMastered, resetProgress, useProgress } from '../lib/progress'
import { ACCENT, CLASS_HEX, INK, INK_3, LINE, divergingColor } from '../lib/colors'
import { ArrowRightIcon, CheckIcon, ResetIcon } from '../components/icons'

/** Subtle live animated hero canvas with pointer-reactive probability probe. */
function HeroCanvas() {
  const ref = useRef<HTMLCanvasElement>(null)
  const probeRef = useRef<{ x: number; y: number } | null>(null)

  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')!
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    let raf = 0

    const pts = Array.from({ length: 42 }, (_, i) => {
      const a = (i / 21) * Math.PI * 1.45 + (i % 2) * Math.PI
      const r = 0.25 + ((i % 21) / 21) * 0.65
      return {
        x: Math.cos(a) * r,
        y: Math.sin(a) * r,
        label: i % 2,
      }
    })

    const fieldAt = (x: number, y: number, phase: number) => {
      const r = Math.hypot(x, y)
      const ang = Math.atan2(y, x)
      return Math.sin(r * 5.2 - ang - phase)
    }

    const render = (t: number) => {
      const W = 520
      const H = 360
      if (canvas.width !== W) {
        canvas.width = W
        canvas.height = H
      }
      const res = 56
      const tmp = document.createElement('canvas')
      tmp.width = res
      tmp.height = res
      const tctx = tmp.getContext('2d')!
      const img = tctx.createImageData(res, res)
      let k = 0
      const phase = t * 0.0007
      for (let j = 0; j < res; j++) {
        const y = (j / res) * 2 - 1
        for (let i = 0; i < res; i++) {
          const x = (i / res) * 2 - 1
          const rgb = divergingColor(fieldAt(x, y, phase), 0.45)
          img.data[k++] = rgb[0]
          img.data[k++] = rgb[1]
          img.data[k++] = rgb[2]
          img.data[k++] = 255
        }
      }
      tctx.putImageData(img, 0, 0)
      ctx.imageSmoothingEnabled = true
      ctx.imageSmoothingQuality = 'high'
      ctx.drawImage(tmp, 0, 0, W, H)

      ctx.strokeStyle = 'rgba(29, 40, 54, 0.12)'
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(W / 2, 0)
      ctx.lineTo(W / 2, H)
      ctx.moveTo(0, H / 2)
      ctx.lineTo(W, H / 2)
      ctx.stroke()

      for (const p of pts) {
        const px = W / 2 + p.x * (W * 0.4)
        const py = H / 2 + p.y * (H * 0.42)
        ctx.beginPath()
        ctx.arc(px, py, 5, 0, Math.PI * 2)
        ctx.fillStyle = CLASS_HEX[p.label]
        ctx.fill()
        ctx.lineWidth = 1.6
        ctx.strokeStyle = 'rgba(255,255,255,0.9)'
        ctx.stroke()
      }

      const pr = probeRef.current
      if (pr) {
        const nx = (pr.x / W) * 2 - 1
        const ny = (pr.y / H) * 2 - 1
        const pBlue = 1 / (1 + Math.exp(-fieldAt(nx, ny, phase) * 2.4))
        ctx.save()
        ctx.strokeStyle = 'rgba(29,40,54,0.38)'
        ctx.setLineDash([4, 4])
        ctx.beginPath()
        ctx.moveTo(pr.x, 0); ctx.lineTo(pr.x, H)
        ctx.moveTo(0, pr.y); ctx.lineTo(W, pr.y)
        ctx.stroke()
        ctx.setLineDash([])
        ctx.beginPath()
        ctx.arc(pr.x, pr.y, 7, 0, Math.PI * 2)
        ctx.fillStyle = pBlue >= 0.5 ? CLASS_HEX[1] : CLASS_HEX[0]
        ctx.fill()
        ctx.lineWidth = 2.4
        ctx.strokeStyle = '#ffffff'
        ctx.stroke()
        const bx = Math.min(W - 118, Math.max(8, pr.x + 12))
        const by = Math.max(8, pr.y - 32)
        ctx.fillStyle = 'rgba(29,40,54,0.88)'
        ctx.beginPath()
        ctx.roundRect(bx, by, 108, 24, 6)
        ctx.fill()
        ctx.fillStyle = '#fff'
        ctx.font = '600 11px "JetBrains Mono", monospace'
        ctx.fillText(`P(blue)=${(pBlue * 100).toFixed(0)}%`, bx + 10, by + 16)
        ctx.restore()
      }

      if (!reduced) raf = requestAnimationFrame(render)
    }

    render(0)
    return () => cancelAnimationFrame(raf)
  }, [])

  return (
    <canvas
      ref={ref}
      style={{ width: '100%', height: 'auto', display: 'block', cursor: 'crosshair' }}
      aria-label="Interactive spiral decision boundary preview"
      onPointerMove={(e) => {
        const rect = e.currentTarget.getBoundingClientRect()
        probeRef.current = {
          x: ((e.clientX - rect.left) / rect.width) * 520,
          y: ((e.clientY - rect.top) / rect.height) * 360,
        }
      }}
      onPointerLeave={() => {
        probeRef.current = null
      }}
    />
  )
}

/** Crisp procedural canvas schematic thumbnail tailored to each topic route. */
function TopicThumb({ path }: { path: string }) {
  const ref = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const c = ref.current
    if (!c) return
    const W = 280
    const H = 96
    c.width = W
    c.height = H
    const ctx = c.getContext('2d')!
    ctx.fillStyle = '#f7f4ee'
    ctx.fillRect(0, 0, W, H)

    const dot = (x: number, y: number, color: string, r = 4) => {
      ctx.beginPath()
      ctx.arc(x, y, r, 0, Math.PI * 2)
      ctx.fillStyle = color
      ctx.fill()
      ctx.lineWidth = 1.2
      ctx.strokeStyle = '#fff'
      ctx.stroke()
    }

    if (path.includes('backprop')) {
      ctx.strokeStyle = CLASS_HEX[1]; ctx.lineWidth = 1.8
      ctx.beginPath(); ctx.moveTo(46, 30); ctx.lineTo(118, 48); ctx.lineTo(192, 34); ctx.stroke()
      ctx.strokeStyle = CLASS_HEX[0]; ctx.lineWidth = 2; ctx.setLineDash([4, 3])
      ctx.beginPath(); ctx.moveTo(234, 48); ctx.lineTo(192, 62); ctx.lineTo(118, 48); ctx.lineTo(46, 68); ctx.stroke()
      ctx.setLineDash([])
      dot(46, 30, CLASS_HEX[1], 5.5)
      dot(46, 68, CLASS_HEX[1], 5.5)
      dot(118, 48, INK, 7)
      dot(192, 34, ACCENT, 5.5)
      dot(192, 62, ACCENT, 5.5)
      dot(234, 48, CLASS_HEX[0], 6.5)
    } else if (path.includes('activations-conv')) {
      // Left: ReLU/Sigmoid curves
      ctx.strokeStyle = LINE; ctx.beginPath(); ctx.moveTo(18, 68); ctx.lineTo(126, 68); ctx.moveTo(72, 16); ctx.lineTo(72, 82); ctx.stroke()
      ctx.strokeStyle = CLASS_HEX[1]; ctx.lineWidth = 2.2; ctx.beginPath()
      for (let i = 0; i <= 40; i++) {
        const z = (i / 40) * 10 - 5
        const x = 18 + (i / 40) * 108
        const y = 72 - (1 / (1 + Math.exp(-z))) * 48
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y)
      }
      ctx.stroke()
      // Right: 3x3 filter grid
      const vals = [-1, 0, 1, -1, 0, 1, -1, 0, 1]
      vals.forEach((v, idx) => {
        const r = Math.floor(idx / 3)
        const col = idx % 3
        ctx.fillStyle = v < 0 ? 'rgba(237,132,62,0.45)' : v > 0 ? 'rgba(43,133,196,0.45)' : '#ece6da'
        ctx.fillRect(166 + col * 24, 18 + r * 20, 21, 17)
      })
    } else if (path.includes('gradient-descent')) {
      for (let r = 6; r >= 1; r--) {
        ctx.beginPath()
        ctx.ellipse(W * 0.66, H * 0.56, r * 28, r * 11, -0.25, 0, Math.PI * 2)
        ctx.strokeStyle = `rgba(48,135,111,${0.12 + (6 - r) * 0.08})`
        ctx.stroke()
      }
      ctx.strokeStyle = CLASS_HEX[0]
      ctx.lineWidth = 2.2
      ctx.beginPath()
      ctx.moveTo(46, 22)
      ctx.lineTo(76, 72)
      ctx.lineTo(118, 36)
      ctx.lineTo(152, 60)
      ctx.lineTo(184, 52)
      ctx.stroke()
      dot(184, 52, CLASS_HEX[0], 5)
      dot(46, 22, INK, 4)
    } else if (path.includes('linear-regression')) {
      ctx.strokeStyle = 'rgba(237,132,62,0.7)'
      ctx.lineWidth = 1.4
      const pts = [[35, 72], [72, 56], [108, 62], [148, 42], [190, 46], [230, 24], [250, 30]]
      pts.forEach(([x, y]) => {
        const ly = 78 - x * 0.22
        ctx.beginPath()
        ctx.moveTo(x, y)
        ctx.lineTo(x, ly)
        ctx.stroke()
      })
      ctx.strokeStyle = INK
      ctx.lineWidth = 2.4
      ctx.beginPath()
      ctx.moveTo(20, 74)
      ctx.lineTo(260, 21)
      ctx.stroke()
      pts.forEach(([x, y]) => dot(x, y, CLASS_HEX[1]))
    } else if (path.includes('logistic-regression')) {
      ctx.strokeStyle = LINE
      ctx.setLineDash([3, 3])
      ctx.beginPath()
      ctx.moveTo(0, H / 2)
      ctx.lineTo(W, H / 2)
      ctx.stroke()
      ctx.setLineDash([])
      ctx.strokeStyle = INK
      ctx.lineWidth = 2.4
      ctx.beginPath()
      for (let i = 0; i <= 60; i++) {
        const t = (i / 60) * 10 - 5
        const x = 24 + (i / 60) * (W - 48)
        const y = H - 14 - (1 / (1 + Math.exp(-t * 1.1))) * (H - 28)
        if (i === 0) ctx.moveTo(x, y)
        else ctx.lineTo(x, y)
      }
      ctx.stroke()
      dot(62, 76, CLASS_HEX[0])
      dot(92, 68, CLASS_HEX[0])
      dot(192, 26, CLASS_HEX[1])
      dot(220, 20, CLASS_HEX[1])
    } else if (path.includes('knn')) {
      const a = [[65, 34], [88, 62], [116, 42]]
      const b = [[176, 36], [202, 64], [186, 68]]
      ctx.strokeStyle = 'rgba(29,40,54,0.35)'
      ctx.setLineDash([3, 3])
      a.forEach(([x, y]) => {
        ctx.beginPath()
        ctx.moveTo(138, 48)
        ctx.lineTo(x, y)
        ctx.stroke()
      })
      ctx.setLineDash([])
      a.forEach(([x, y]) => dot(x, y, CLASS_HEX[0]))
      b.forEach(([x, y]) => dot(x, y, CLASS_HEX[1]))
      dot(138, 48, INK, 5.5)
    } else if (path.includes('kmeans')) {
      const groups: [number, number, string][] = [[72, 48, CLASS_HEX[0]], [148, 30, CLASS_HEX[1]], [204, 62, CLASS_HEX[2]]]
      groups.forEach(([cx, cy, col]) => {
        ctx.fillStyle = col
        ctx.globalAlpha = 0.14
        ctx.beginPath()
        ctx.arc(cx, cy, 28, 0, Math.PI * 2)
        ctx.fill()
        ctx.globalAlpha = 1
        ;[[-14, -8], [10, -10], [12, 10], [-8, 12]].forEach(([dx, dy]) => dot(cx + dx, cy + dy, col, 3.2))
        ctx.beginPath()
        ctx.arc(cx, cy, 6.5, 0, Math.PI * 2)
        ctx.fillStyle = col
        ctx.fill()
        ctx.strokeStyle = INK
        ctx.lineWidth = 1.6
        ctx.stroke()
      })
    } else if (path.includes('decision-tree')) {
      ctx.fillStyle = 'rgba(237,132,62,0.18)'
      ctx.fillRect(0, 0, 128, H)
      ctx.fillStyle = 'rgba(43,133,196,0.18)'
      ctx.fillRect(128, 0, W - 128, 52)
      ctx.fillStyle = 'rgba(59,156,112,0.18)'
      ctx.fillRect(128, 52, W - 128, H - 52)
      ctx.strokeStyle = INK
      ctx.lineWidth = 1.8
      ctx.beginPath()
      ctx.moveTo(128, 0)
      ctx.lineTo(128, H)
      ctx.moveTo(128, 52)
      ctx.lineTo(W, 52)
      ctx.stroke()
      dot(56, 38, CLASS_HEX[0])
      dot(90, 68, CLASS_HEX[0])
      dot(188, 28, CLASS_HEX[1])
      dot(230, 74, CLASS_HEX[2])
    } else if (path.includes('svm')) {
      ctx.fillStyle = 'rgba(237,132,62,0.12)'
      ctx.beginPath()
      ctx.moveTo(0, 0); ctx.lineTo(160, 0); ctx.lineTo(95, H); ctx.lineTo(0, H); ctx.closePath(); ctx.fill()
      ctx.fillStyle = 'rgba(43,133,196,0.12)'
      ctx.beginPath()
      ctx.moveTo(195, 0); ctx.lineTo(W, 0); ctx.lineTo(W, H); ctx.lineTo(130, H); ctx.closePath(); ctx.fill()
      ctx.strokeStyle = INK
      ctx.lineWidth = 2.2
      ctx.beginPath()
      ctx.moveTo(177, 0); ctx.lineTo(112, H); ctx.stroke()
      ctx.setLineDash([4, 4])
      ctx.lineWidth = 1.4
      ctx.beginPath()
      ctx.moveTo(157, 0); ctx.lineTo(92, H)
      ctx.moveTo(197, 0); ctx.lineTo(132, H)
      ctx.stroke()
      ctx.setLineDash([])
      dot(124, 48, CLASS_HEX[0], 5)
      dot(164, 48, CLASS_HEX[1], 5)
    } else if (path.includes('naive-bayes')) {
      [[90, 50, CLASS_HEX[0], 34, 18], [186, 46, CLASS_HEX[1], 24, 30]].forEach(([x, y, col, rx, ry]) => {
        ctx.strokeStyle = col as string
        ctx.lineWidth = 1.6
        ctx.setLineDash([4, 3])
        ctx.beginPath(); ctx.ellipse(x as number, y as number, (rx as number) * 1.45, (ry as number) * 1.25, 0, 0, Math.PI * 2); ctx.stroke()
        ctx.setLineDash([])
        ctx.beginPath(); ctx.ellipse(x as number, y as number, rx as number, ry as number, 0, 0, Math.PI * 2); ctx.stroke()
        dot(x as number, y as number, col as string, 4)
      })
    } else if (path.includes('pca')) {
      ctx.strokeStyle = ACCENT
      ctx.lineWidth = 2.4
      ctx.beginPath(); ctx.moveTo(46, 80); ctx.lineTo(234, 16); ctx.stroke()
      ctx.strokeStyle = CLASS_HEX[0]
      ctx.lineWidth = 1.8
      ctx.beginPath(); ctx.moveTo(140, 48); ctx.lineTo(126, 20); ctx.stroke()
      for (let i = 0; i < 12; i++) {
        const t = (i / 11) * 1.6 - 0.8
        const x = 140 + t * 88 + (i % 2 ? 8 : -9)
        const y = 48 - t * 30 + (i % 3 ? -8 : 10)
        dot(x, y, CLASS_HEX[1], 3.3)
      }
    } else if (path.includes('neural-network')) {
      const cols = [62, 140, 218]
      const ys = [[26, 70], [18, 48, 78], [48]]
      ctx.strokeStyle = 'rgba(43,133,196,0.45)'
      ctx.lineWidth = 1.5
      ys[0].forEach((y1) => ys[1].forEach((y2) => { ctx.beginPath(); ctx.moveTo(cols[0], y1); ctx.lineTo(cols[1], y2); ctx.stroke() }))
      ctx.strokeStyle = 'rgba(237,132,62,0.5)'
      ys[1].forEach((y1) => ys[2].forEach((y2) => { ctx.beginPath(); ctx.moveTo(cols[1], y1); ctx.lineTo(cols[2], y2); ctx.stroke() }))
      ys.forEach((arr, ci) => arr.forEach((y) => dot(cols[ci], y, ci === 0 ? CLASS_HEX[0] : ci === 2 ? ACCENT : INK, 6)))
    } else if (path.includes('digits')) {
      ctx.fillStyle = '#11161d'
      ctx.fillRect(W / 2 - 36, 12, 72, 72)
      ctx.strokeStyle = '#ffffff'
      ctx.lineWidth = 7
      ctx.lineCap = 'round'
      ctx.lineJoin = 'round'
      ctx.beginPath()
      ctx.moveTo(W / 2 - 14, 30)
      ctx.quadraticCurveTo(W / 2 + 18, 22, W / 2 + 8, 44)
      ctx.lineTo(W / 2 - 12, 66)
      ctx.lineTo(W / 2 + 14, 66)
      ctx.stroke()
    } else if (path.includes('builder')) {
      const blocks = [
        [24, 38, '#d4ddd9'],
        [68, 48, CLASS_HEX[1]],
        [116, 36, ACCENT],
        [162, 42, CLASS_HEX[0]],
        [208, 24, CLASS_HEX[2]],
      ] as const
      blocks.forEach(([x, h, col], i) => {
        ctx.fillStyle = col
        ctx.fillRect(x, 48 - h / 2, 28, h)
        if (i < blocks.length - 1) {
          ctx.strokeStyle = INK_3
          ctx.beginPath()
          ctx.moveTo(x + 30, 48)
          ctx.lineTo(x + 42, 48)
          ctx.stroke()
        }
      })
    }
  }, [path])

  return (
    <div className="topic-thumb">
      <canvas ref={ref} />
    </div>
  )
}

export default function Home() {
  const progress = useProgress()
  const allRoutes = [...LEARN_ROUTES, ...PLAYGROUND_ROUTES]
  const masteredCount = allRoutes.filter((r) => isTopicMastered(progress, r.path)).length
  const nextRoute = allRoutes.find((r) => !isTopicMastered(progress, r.path)) ?? allRoutes[0]
  const pct = Math.round((masteredCount / allRoutes.length) * 100)

  const renderCard = (r: (typeof allRoutes)[number]) => {
    const mastered = isTopicMastered(progress, r.path)
    return (
      <a key={r.path} href={href(r.path)} className="topic-card">
        <TopicThumb path={r.path} />
        <h3>{r.title}</h3>
        <p>{r.blurb}</p>
        <div className="meta">
          {r.tags.map((t) => (
            <span key={t} className="badge">{t}</span>
          ))}
          {mastered && (
            <span className="mastered-pill">
              <CheckIcon size={11} /> Mastered
            </span>
          )}
        </div>
      </a>
    )
  }

  return (
    <article className="page">
      <section className="hero">
        <div>
          <div className="eyebrow">Interactive Machine Learning Lab</div>
          <h1>Learn machine learning by playing with it</h1>
          <p className="lede">
            Master 9 classic algorithms and 5 deep-learning playgrounds with clickable live formulas, hands-on missions,
            intuition quizzes, and real neural networks running right inside your browser.
          </p>
          <div className="hero-actions">
            <a href={href('/playground/backprop')} className="btn btn-primary" id="home-cta-bp">
              Try Backprop Microscope <ArrowRightIcon size={15} />
            </a>
            <a href={href('/playground/neural-network')} className="btn" id="home-cta-nn">
              Neural Playground
            </a>
          </div>
        </div>
        <div className="hero-art">
          <HeroCanvas />
        </div>
      </section>

      <div className="roadmap-bar">
        <div className="roadmap-meter">
          <div className="field-label">
            <span>Your Mastery Progress</span>
            <span className="field-value">{masteredCount} / {allRoutes.length} topics ({pct}%)</span>
          </div>
          <div className="roadmap-track">
            <div className="roadmap-fill" style={{ width: `${pct}%` }} />
          </div>
        </div>
        <a href={href(nextRoute.path)} className="btn btn-sm btn-primary" id="home-continue">
          {masteredCount === 0 ? 'Start' : 'Continue'}: {nextRoute.title} <ArrowRightIcon size={13} />
        </a>
        {masteredCount > 0 && (
          <button type="button" className="btn btn-sm btn-ghost" id="home-reset-progress" onClick={resetProgress}>
            <ResetIcon size={13} /> Reset
          </button>
        )}
      </div>

      <div className="section-title">
        <h2>Playgrounds</h2>
        <span className="muted" style={{ fontSize: '0.86rem' }}>Deep learning, backprop & architecture design</span>
      </div>
      <div className="card-grid">{PLAYGROUND_ROUTES.map(renderCard)}</div>

      <div className="section-title">
        <h2>Algorithms</h2>
        <span className="muted" style={{ fontSize: '0.86rem' }}>9 visual lessons with live formulas & quizzes</span>
      </div>
      <div className="card-grid">{LEARN_ROUTES.map(renderCard)}</div>
    </article>
  )
}
