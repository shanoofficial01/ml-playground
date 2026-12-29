import { useEffect, useMemo, useRef, useState } from 'react'
import { LessonLayout } from '../../components/LessonLayout'
import { Plot2D, strokeLine } from '../../components/Plot2D'
import { Formula } from '../../components/Formula'
import { InteractiveFormula } from '../../components/InteractiveFormula'
import { CatStoryPlayer } from '../../components/CatStoryPlayer'
import { LessonNav, StoryCheck } from '../../components/StoryCheck'
import { MiniBarChart } from '../../components/MiniChart'
import { Callout, Legend, Slider, Stat, Toggle } from '../../components/ui'
import { PauseIcon, PlayIcon, ResetIcon } from '../../components/icons'
import { ACCENT, CLASS_HEX, INK } from '../../lib/colors'
import type { Point } from '../../lib/datasets'
import { computePCA2D } from '../../lib/models/pca'
import { gaussian, makeRng } from '../../lib/rng'

function generateCorrelatedCloud(corr: number, angleDeg: number, spreadX: number, spreadY: number, seed = 21): Point[] {
  const rng = makeRng(seed)
  const rad = (angleDeg * Math.PI) / 180
  const cos = Math.cos(rad)
  const sin = Math.sin(rad)
  const c = Math.max(-0.98, Math.min(0.98, corr))
  const s = Math.sqrt(1 - c * c)
  const pts: Point[] = []
  for (let i = 0; i < 110; i++) {
    const z1 = gaussian(rng, 0, 1)
    const z2 = gaussian(rng, 0, 1)
    const ux = z1 * spreadX
    const uy = (c * z1 + s * z2) * spreadY
    const x = ux * cos - uy * sin
    const y = ux * sin + uy * cos
    pts.push({
      x: Math.max(-5.6, Math.min(5.6, x)),
      y: Math.max(-5.6, Math.min(5.6, y)),
      label: 0,
    })
  }
  return pts
}

function drawArrow(
  ctx: CanvasRenderingContext2D,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  color: string,
  label: string,
) {
  const angle = Math.atan2(y2 - y1, x2 - x1)
  const head = 9
  ctx.save()
  ctx.strokeStyle = color
  ctx.fillStyle = color
  ctx.lineWidth = 3
  ctx.lineCap = 'round'
  ctx.beginPath()
  ctx.moveTo(x1, y1)
  ctx.lineTo(x2, y2)
  ctx.stroke()
  ctx.beginPath()
  ctx.moveTo(x2, y2)
  ctx.lineTo(x2 - head * Math.cos(angle - Math.PI / 6), y2 - head * Math.sin(angle - Math.PI / 6))
  ctx.lineTo(x2 - head * Math.cos(angle + Math.PI / 6), y2 - head * Math.sin(angle + Math.PI / 6))
  ctx.closePath()
  ctx.fill()
  ctx.font = '600 11px "JetBrains Mono", monospace'
  ctx.fillText(label, x2 + Math.cos(angle) * 10 - 10, y2 + Math.sin(angle) * 10 + 4)
  ctx.restore()
}

export default function PCA() {
  const [corr, setCorr] = useState(0.78)
  const [angle, setAngle] = useState(28)
  const [spreadX, setSpreadX] = useState(2.3)
  const [spreadY, setSpreadY] = useState(1.1)
  const [standardize, setStandardize] = useState(false)
  const [projT, setProjT] = useState(0)
  const [animating, setAnimating] = useState(false)
  const [extra, setExtra] = useState<Point[]>([])
  const [customPoints, setCustomPoints] = useState<Point[] | null>(null)
  const dragIdxRef = useRef<number | null>(null)

  const basePts = useMemo(() => generateCorrelatedCloud(corr, angle, spreadX, spreadY), [corr, angle, spreadX, spreadY])
  const points = useMemo(() => (customPoints ?? [...basePts, ...extra]), [customPoints, basePts, extra])

  const pca = useMemo(() => computePCA2D(points, standardize), [points, standardize])

  useEffect(() => {
    if (!animating) return
    let raf = 0
    let startTime = 0
    const from = projT >= 0.99 ? 1 : projT
    const to = projT >= 0.99 ? 0 : 1
    const dur = 1100
    const tick = (now: number) => {
      if (!startTime) startTime = now
      const p = Math.min(1, (now - startTime) / dur)
      const eased = 0.5 - 0.5 * Math.cos(Math.PI * p)
      setProjT(from + (to - from) * eased)
      if (p < 1) raf = requestAnimationFrame(tick)
      else setAnimating(false)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [animating])

  const displayedPoints = useMemo(
    () =>
      points.map((p, i) => {
        const pr = pca.projectedWorld[i]
        return {
          x: p.x + (pr.x - p.x) * projT,
          y: p.y + (pr.y - p.y) * projT,
          label: 1,
        }
      }),
    [points, pca, projT],
  )

  const sx = standardize ? pca.stdX : 1
  const sy = standardize ? pca.stdY : 1
  const pc1World = [pca.v1[0] * sx, pca.v1[1] * sy] as const
  const pc2World = [pca.v2[0] * sx, pca.v2[1] * sy] as const

  const varianceBars = [
    { label: 'PC1', value: pca.explained1 * 100, color: ACCENT, highlight: true, displayValue: `${(pca.explained1 * 100).toFixed(1)}%` },
    { label: 'PC2', value: pca.explained2 * 100, color: CLASS_HEX[0], highlight: false, displayValue: `${(pca.explained2 * 100).toFixed(1)}%` },
  ]

  return (
    <LessonLayout
      title="Principal Component Analysis (PCA)"
      lede="Mochi shines a flashlight on a 2-D cloud of yarn balls to find the angle where their 1-D shadows stretch widest — squashing two columns into one while losing as little info as possible!"
      story={
        <CatStoryPlayer
          topic="pca"
          live={{ projT, explained1: pca.explained1 }}
          liveBadge={`Shadow keeps ${(pca.explained1 * 100).toFixed(0)}% · Flattened ${Math.round(projT * 100)}%`}
        />
      }
      visual={
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <Plot2D
            id="pca-plot"
            domain={[-6, 6]}
            points={displayedPoints}
            pointStyle={() => ({ fill: CLASS_HEX[1], radius: 4.4, alpha: 0.85 })}
            onPointerDown={(w, e) => {
              let best = -1
              let bestD = 0.42
              for (let i = 0; i < points.length; i++) {
                const d = Math.hypot(displayedPoints[i].x - w.x, displayedPoints[i].y - w.y)
                if (d < bestD) {
                  bestD = d
                  best = i
                }
              }
              if (best >= 0) {
                dragIdxRef.current = best
                e.currentTarget.setPointerCapture(e.pointerId)
              } else {
                setCustomPoints(null)
                setExtra((ex) => [...ex, { x: w.x, y: w.y, label: 0 }])
              }
            }}
            onPointerMove={(w) => {
              const idx = dragIdxRef.current
              if (idx === null) return
              const next = [...points]
              next[idx] = { x: Math.max(-5.8, Math.min(5.8, w.x)), y: Math.max(-5.8, Math.min(5.8, w.y)), label: 0 }
              setCustomPoints(next)
            }}
            onPointerUp={() => {
              dragIdxRef.current = null
            }}
            draw={(ctx, v) => {
              // Full PC1 line
              const nx = -pc1World[1]
              const ny = pc1World[0]
              const cLine = -(nx * pca.meanX + ny * pca.meanY)
              strokeLine(ctx, v, nx, ny, cLine, 'rgba(48, 135, 111, 0.35)', 1.8, [6, 5])

              // Faint originals + projection error drop lines
              ctx.save()
              ctx.strokeStyle = 'rgba(237, 132, 62, 0.45)'
              ctx.lineWidth = 1.15
              ctx.beginPath()
              for (let i = 0; i < points.length; i++) {
                const p = points[i]
                const pr = pca.projectedWorld[i]
                ctx.moveTo(v.px(p.x), v.py(p.y))
                ctx.lineTo(v.px(pr.x), v.py(pr.y))
              }
              ctx.stroke()
              if (projT > 0.02) {
                ctx.fillStyle = 'rgba(43, 133, 196, 0.22)'
                for (const p of points) {
                  ctx.beginPath()
                  ctx.arc(v.px(p.x), v.py(p.y), 3, 0, Math.PI * 2)
                  ctx.fill()
                }
              }
              ctx.restore()
            }}
            drawOver={(ctx, v) => {
              const mx = v.px(pca.meanX)
              const my = v.py(pca.meanY)
              const len1 = 2 * Math.sqrt(pca.lambda1)
              const len2 = 2 * Math.sqrt(pca.lambda2)
              drawArrow(
                ctx,
                mx,
                my,
                v.px(pca.meanX + pc1World[0] * len1),
                v.py(pca.meanY + pc1World[1] * len1),
                ACCENT,
                'PC1',
              )
              drawArrow(
                ctx,
                mx,
                my,
                v.px(pca.meanX + pc2World[0] * len2),
                v.py(pca.meanY + pc2World[1] * len2),
                CLASS_HEX[0],
                'PC2',
              )
              ctx.save()
              ctx.beginPath()
              ctx.arc(mx, my, 5, 0, Math.PI * 2)
              ctx.fillStyle = INK
              ctx.fill()
              ctx.strokeStyle = '#ffffff'
              ctx.lineWidth = 1.5
              ctx.stroke()
              ctx.restore()
            }}
            hint="Drag points or click to add · Animate collapse onto PC1"
          />
          <Legend
            items={[
              { color: ACCENT, label: 'PC1 (max variance)' },
              { color: CLASS_HEX[0], label: 'PC2 & projection error lines' },
              { color: CLASS_HEX[1], label: 'Data points' },
            ]}
          />
          <div>
            <div className="field-label" style={{ marginBottom: 6 }}>
              <span>Explained variance ratio</span>
              <span className="muted" style={{ fontSize: '0.75rem' }}>PC1 + PC2 = 100%</span>
            </div>
            <MiniBarChart items={varianceBars} height={106} maxValue={100} yFormat={(v) => `${v.toFixed(0)}%`} />
          </div>
        </div>
      }
      controls={
        <>
          <Slider
            id="pca-corr"
            label="Correlation"
            value={corr}
            min={-0.95}
            max={0.95}
            step={0.05}
            onChange={(v) => { setCustomPoints(null); setCorr(v) }}
            format={(v) => v.toFixed(2)}
          />
          <Slider
            id="pca-angle"
            label="Rotation"
            value={angle}
            min={0}
            max={180}
            step={2}
            onChange={(v) => { setCustomPoints(null); setAngle(v) }}
            format={(v) => `${v}°`}
          />
          <Slider
            id="pca-sx"
            label="Spread X"
            value={spreadX}
            min={0.4}
            max={3.0}
            step={0.1}
            onChange={(v) => { setCustomPoints(null); setSpreadX(v) }}
            format={(v) => v.toFixed(1)}
          />
          <Slider
            id="pca-sy"
            label="Spread Y"
            value={spreadY}
            min={0.4}
            max={3.0}
            step={0.1}
            onChange={(v) => { setCustomPoints(null); setSpreadY(v) }}
            format={(v) => v.toFixed(1)}
          />
          <Toggle id="pca-std" label="Standardize features first (z-score)" checked={standardize} onChange={setStandardize} />
          <Slider
            id="pca-proj"
            label="Collapse onto PC1"
            value={projT}
            min={0}
            max={1}
            step={0.02}
            onChange={(v) => { setAnimating(false); setProjT(v) }}
            format={(v) => `${Math.round(v * 100)}%`}
          />
          <div className="control-row">
            <button
              type="button"
              className="btn btn-primary"
              id="pca-animate"
              onClick={() => setAnimating((a) => !a)}
            >
              {animating ? <PauseIcon /> : <PlayIcon />} {animating ? 'Pause' : projT >= 0.99 ? 'Restore 2-D' : 'Project onto PC1'}
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              id="pca-reset"
              onClick={() => { setCustomPoints(null); setExtra([]); setProjT(0); setAnimating(false) }}
            >
              <ResetIcon /> Reset
            </button>
          </div>
          <hr className="divider" />
          <div className="stats">
            <Stat label="PC1 var." value={`${(pca.explained1 * 100).toFixed(1)}%`} />
            <Stat label="Recon. MSE" value={pca.reconstructionMse.toFixed(2)} />
            <Stat label="Angle" value={`${pca.angleDeg.toFixed(0)}°`} />
          </div>
        </>
      }
      how={
        <>
          <p>
            Imagine holding a flashlight above a messy 2-D rug of yarn balls and projecting their shadows onto a single stick.
            <strong> PC1</strong> (the teal arrow) is the stick direction that makes the shadows spread out the <em>widest</em> —
            which automatically makes the orange drop-lines (errors from flattening) as short as possible!
          </p>
          <p>
            Watch out for units! If X is measured in huge centimeters and Y is tiny meters, X will hog PC1 purely because its
            numbers are bigger. Turning on <strong>Standardize features first</strong> puts both rulers on the same scale first.
          </p>
          <Callout>
            <span>
              <strong>Try it:</strong> set <em>Spread X</em> to <code>3.0</code>, <em>Spread Y</em> to <code>0.5</code>, and{' '}
              <em>Rotation</em> to <code>0°</code>. Then flip <em>Standardize features first</em> — watch PC1 swing toward 45°
              because both directions suddenly count equally!
            </span>
          </Callout>
        </>
      }
      math={
        <>
          <p>How much X and Y move together (bigger diagonal = wider spread):</p>
          <Formula tex={`\\Sigma = \\begin{bmatrix} ${pca.cov[0][0].toFixed(2)} & ${pca.cov[0][1].toFixed(2)} \\\\ ${pca.cov[1][0].toFixed(2)} & ${pca.cov[1][1].toFixed(2)} \\end{bmatrix}`} caption="Covariance matrix — tells Mochi which way the cloud leans!" />
          <InteractiveFormula
            title="How much of the story survives in 1-D"
            tokens={[
              { id: 'exp', story: 'Story kept', tex: '\\text{var}_1', label: 'Fraction of info saved by PC1', mlTerm: 'Explained variance ratio', meaning: 'If this is 90%, squashing to 1 line keeps 90% of the shape!', value: `${(pca.explained1 * 100).toFixed(1)}%`, tone: 'c' },
              { id: 'eq', story: '=', tex: '=', interactive: false },
              { id: 'l1', story: 'PC1 shadow spread', tex: '\\lambda_1', label: 'Spread along the main teal arrow', mlTerm: 'Top eigenvalue λ₁', meaning: 'Bigger λ₁ means the flashlight found an awesome wide shadow.', value: pca.lambda1.toFixed(2), tone: 'b' },
              { id: 'div', story: '÷', tex: '/', interactive: false },
              { id: 'tot', story: '(PC1 + PC2 spread)', tex: '(\\lambda_1 + \\lambda_2)', label: 'Total spread in both directions', mlTerm: 'Total variance (trace)', meaning: `λ₂ = ${pca.lambda2.toFixed(2)} is the tiny leftover spread we drop when collapsing!`, value: (pca.lambda1 + pca.lambda2).toFixed(2), tone: 'a' },
            ]}
            substitutedTex={`${(pca.explained1 * 100).toFixed(1)}\\% = \\frac{${pca.lambda1.toFixed(2)}}{${pca.lambda1.toFixed(2)} + ${pca.lambda2.toFixed(2)}}`}
          />
        </>
      }
      footer={
        <>
          <StoryCheck
            path="/learn/pca"
            experimentTitle="Squash 2-D down to a 1-D shadow!"
            experimentPrompt="Hit Project onto PC1 (or slide Collapse onto PC1 to 100%). Notice how orange drop-lines show exactly what tiny info gets lost!"
            liveReaction={
              projT >= 0.95
                ? `Squashed onto PC1! You kept ${(pca.explained1 * 100).toFixed(1)}% of the yarn-ball story in just one line.`
                : `Right now PC1 holds ${(pca.explained1 * 100).toFixed(1)}% of total spread. Drag Collapse onto PC1 to flatten!`
            }
          />
          <LessonNav currentPath="/learn/pca" />
        </>
      }
    />
  )
}
