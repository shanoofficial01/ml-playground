import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { LessonLayout } from '../../components/LessonLayout'
import { Plot2D, strokePath } from '../../components/Plot2D'
import { Formula, M } from '../../components/Formula'
import { InteractiveFormula } from '../../components/InteractiveFormula'
import { CatStoryPlayer } from '../../components/CatStoryPlayer'
import { LessonNav, StoryCheck } from '../../components/StoryCheck'
import { MiniChart } from '../../components/MiniChart'
import { Callout, Legend, Segmented, Select, Slider, Stat, Toggle } from '../../components/ui'
import { PauseIcon, PlayIcon, ResetIcon, ShuffleIcon, StepIcon } from '../../components/icons'
import { ACCENT, CLASS_HEX, INK } from '../../lib/colors'
import { makeRegression, type Point, type RegressionShape } from '../../lib/datasets'
import { randomSeed } from '../../lib/rng'

type SolverMode = 'closed' | 'gd'

function polyFeatures(x: number, degree: number): number[] {
  const u = x / 5 // Normalize [-5, 5] → [-1, 1] for numeric stability.
  const f = new Array<number>(degree + 1)
  f[0] = 1
  for (let d = 1; d <= degree; d++) f[d] = f[d - 1] * u
  return f
}

function predictY(w: number[], x: number): number {
  const f = polyFeatures(x, w.length - 1)
  let s = 0
  for (let i = 0; i < w.length; i++) s += w[i] * f[i]
  return s
}

/** Solve A·x = b using Gaussian elimination with partial pivoting. */
function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length
  const M = A.map((row, i) => [...row, b[i]])
  for (let col = 0; col < n; col++) {
    let pivot = col
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r
    }
    if (Math.abs(M[pivot][col]) < 1e-12) M[pivot][col] = 1e-12
    ;[M[col], M[pivot]] = [M[pivot], M[col]]
    const diag = M[col][col]
    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / diag
      for (let c = col; c <= n; c++) M[r][c] -= factor * M[col][c]
    }
  }
  const x = new Array<number>(n).fill(0)
  for (let r = n - 1; r >= 0; r--) {
    let sum = M[r][n]
    for (let c = r + 1; c < n; c++) sum -= M[r][c] * x[c]
    x[r] = sum / M[r][r]
  }
  return x
}

/** Closed-form Ridge regression: (XᵀX + λI')w = Xᵀy (intercept unpenalized). */
function fitRidgeClosedForm(pts: Point[], degree: number, lambda: number): number[] {
  const d = degree + 1
  if (pts.length === 0) return new Array<number>(d).fill(0)
  const XtX = Array.from({ length: d }, () => new Array<number>(d).fill(0))
  const Xty = new Array<number>(d).fill(0)
  for (const p of pts) {
    const f = polyFeatures(p.x, degree)
    for (let i = 0; i < d; i++) {
      Xty[i] += f[i] * p.y
      for (let j = 0; j < d; j++) XtX[i][j] += f[i] * f[j]
    }
  }
  for (let i = 0; i < d; i++) {
    // Tiny jitter on intercept avoids singular matrices with 1 point.
    XtX[i][i] += i === 0 ? 1e-8 : lambda + 1e-8
  }
  return solveLinearSystem(XtX, Xty)
}

function computeStats(pts: Point[], w: number[]) {
  if (!pts.length) return { mse: 0, rmse: 0, r2: 0 }
  const meanY = pts.reduce((a, p) => a + p.y, 0) / pts.length
  let ssRes = 0
  let ssTot = 0
  for (const p of pts) {
    const err = predictY(w, p.x) - p.y
    ssRes += err * err
    const dy = p.y - meanY
    ssTot += dy * dy
  }
  const mse = ssRes / pts.length
  return { mse, rmse: Math.sqrt(mse), r2: ssTot > 1e-9 ? 1 - ssRes / ssTot : 0 }
}

export default function LinearRegression() {
  const [shape, setShape] = useState<RegressionShape>('sine')
  const [noise, setNoise] = useState(0.28)
  const [count, setCount] = useState(26)
  const [seed, setSeed] = useState(11)
  const [degree, setDegree] = useState(3)
  const [lambda, setLambda] = useState(0)
  const [solver, setSolver] = useState<SolverMode>('closed')
  const [lr, setLr] = useState(0.18)
  const [showResiduals, setShowResiduals] = useState(true)
  const [playing, setPlaying] = useState(false)
  const [points, setPoints] = useState<Point[]>(() => makeRegression('sine', { n: 26, noise: 0.28, seed: 11 }))
  const dragIdxRef = useRef<number | null>(null)
  const weightsRef = useRef<number[]>(new Array(degree + 1).fill(0))
  const lossHistRef = useRef<number[]>([])
  const [, setTick] = useState(0)

  const regenerate = useCallback((sh: RegressionShape, n: number, ns: number, sd: number) => {
    setPoints(makeRegression(sh, { n, noise: ns, seed: sd }))
  }, [])

  const resetGD = useCallback((deg: number) => {
    setPlaying(false)
    weightsRef.current = new Array(deg + 1).fill(0)
    lossHistRef.current = []
    setTick((t) => t + 1)
  }, [])

  // Resize GD weights whenever degree or solver changes.
  useEffect(() => {
    if (weightsRef.current.length !== degree + 1) {
      resetGD(degree)
    }
  }, [degree, resetGD])

  const stepGD = useCallback(
    (steps = 1) => {
      if (!points.length) return
      const w = weightsRef.current
      const d = w.length
      const n = points.length
      for (let s = 0; s < steps; s++) {
        const g = new Array<number>(d).fill(0)
        let mse = 0
        for (const p of points) {
          const f = polyFeatures(p.x, d - 1)
          let pred = 0
          for (let i = 0; i < d; i++) pred += w[i] * f[i]
          const err = pred - p.y
          mse += err * err
          for (let i = 0; i < d; i++) g[i] += (2 / n) * err * f[i]
        }
        for (let i = 0; i < d; i++) {
          const reg = i === 0 ? 0 : (2 * lambda * w[i]) / n
          w[i] -= lr * Math.max(-50, Math.min(50, g[i] + reg))
        }
        if (lossHistRef.current.length < 300) lossHistRef.current.push(mse / n)
      }
      setTick((t) => t + 1)
    },
    [points, lambda, lr],
  )

  useEffect(() => {
    if (!playing || solver !== 'gd') return
    let raf = 0
    const loop = () => {
      stepGD(6)
      if (lossHistRef.current.length >= 300) {
        setPlaying(false)
        return
      }
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [playing, solver, stepGD])

  const closedWeights = useMemo(() => fitRidgeClosedForm(points, degree, lambda), [points, degree, lambda])
  const activeWeights = solver === 'closed' ? closedWeights : weightsRef.current
  const stats = useMemo(() => computeStats(points, activeWeights), [points, activeWeights])

  const curvePts = useMemo(() => {
    const out: { x: number; y: number }[] = []
    for (let i = 0; i <= 160; i++) {
      const x = -6 + (i / 160) * 12
      const y = predictY(activeWeights, x)
      out.push({ x, y: Math.max(-14, Math.min(14, y)) })
    }
    return out
  }, [activeWeights])

  return (
    <LessonLayout
      title="Linear & Polynomial Regression"
      lede="Suppose Mochi counts how many fish treats she eats and how long she naps. Draw the best line (or curve) so the orange 'oops!' gaps are as tiny as possible!"
      story={
        <CatStoryPlayer
          topic="linear-regression"
          live={{ degree, r2: stats.r2 }}
          liveBadge={degree >= 6 ? `Degree ${degree}: wiggly!` : `Curve bend = ${degree}`}
        />
      }
      visual={
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <Plot2D
            id="linreg-plot"
            domain={[-6, 6]}
            points={points}
            pointStyle={() => ({ fill: CLASS_HEX[1], radius: 5 })}
            onPointerDown={(w, e) => {
              // Find closest point within ~0.42 world units
              let best = -1
              let bestD = 0.45
              for (let i = 0; i < points.length; i++) {
                const d = Math.hypot(points[i].x - w.x, points[i].y - w.y)
                if (d < bestD) {
                  bestD = d
                  best = i
                }
              }
              if (e.shiftKey || e.button === 2) {
                if (best >= 0) setPoints((ps) => ps.filter((_, i) => i !== best))
                return
              }
              if (best >= 0) {
                dragIdxRef.current = best
                e.currentTarget.setPointerCapture(e.pointerId)
              } else {
                setPoints((ps) => [...ps, { x: w.x, y: w.y, label: 0 }])
              }
            }}
            onPointerMove={(w) => {
              const idx = dragIdxRef.current
              if (idx === null) return
              setPoints((ps) => ps.map((p, i) => (i === idx ? { ...p, x: Math.max(-5.8, Math.min(5.8, w.x)), y: Math.max(-5.8, Math.min(5.8, w.y)) } : p)))
            }}
            onPointerUp={() => {
              dragIdxRef.current = null
            }}
            draw={(ctx, v) => {
              if (showResiduals) {
                ctx.save()
                ctx.strokeStyle = 'rgba(237, 132, 62, 0.72)'
                ctx.lineWidth = 1.6
                ctx.beginPath()
                for (const p of points) {
                  const yhat = predictY(activeWeights, p.x)
                  ctx.moveTo(v.px(p.x), v.py(p.y))
                  ctx.lineTo(v.px(p.x), v.py(Math.max(-6, Math.min(6, yhat))))
                }
                ctx.stroke()
                ctx.restore()
              }
              // Faint closed-form reference curve when stepping GD
              if (solver === 'gd') {
                const ref: { x: number; y: number }[] = []
                for (let i = 0; i <= 120; i++) {
                  const x = -6 + (i / 120) * 12
                  ref.push({ x, y: Math.max(-14, Math.min(14, predictY(closedWeights, x))) })
                }
                strokePath(ctx, v, ref, 'rgba(48, 135, 111, 0.35)', 1.8, [6, 5])
              }
              strokePath(ctx, v, curvePts, INK, 2.8)
            }}
            hint="Drag points · Click empty space to add · Shift/right-click to remove"
          />
          <Legend
            items={[
              { color: CLASS_HEX[1], label: 'Data points' },
              { color: INK, label: solver === 'closed' ? 'Fitted curve' : 'Current GD curve' },
              { color: CLASS_HEX[0], label: 'Residuals (errors)' },
              ...(solver === 'gd' ? [{ color: ACCENT, label: 'Exact optimum (dashed)' }] : []),
            ]}
          />
          {solver === 'gd' && (
            <div style={{ padding: '4px 4px 2px' }}>
              <div className="field-label" style={{ marginBottom: 6 }}>
                <span>MSE during gradient descent</span>
                <span className="field-value">{lossHistRef.current.length} steps</span>
              </div>
              <MiniChart
                series={[{ label: 'MSE', color: CLASS_HEX[0], values: lossHistRef.current }]}
                height={108}
                xLabel="Step"
                emptyText="Press Play or Step to fit with gradient descent"
              />
            </div>
          )}
        </div>
      }
      controls={
        <>
          <Select
            id="linreg-shape"
            label="Data shape"
            value={shape}
            options={[
              { value: 'linear', label: 'Linear' },
              { value: 'quadratic', label: 'Quadratic' },
              { value: 'sine', label: 'Sine wave' },
            ]}
            onChange={(s) => {
              setShape(s)
              regenerate(s, count, noise, seed)
            }}
          />
          <Slider
            id="linreg-count"
            label="Points"
            value={count}
            min={8}
            max={60}
            step={1}
            onChange={(n) => {
              setCount(n)
              regenerate(shape, n, noise, seed)
            }}
          />
          <Slider
            id="linreg-noise"
            label="Noise"
            value={noise}
            min={0}
            max={0.75}
            step={0.05}
            onChange={(ns) => {
              setNoise(ns)
              regenerate(shape, count, ns, seed)
            }}
            format={(v) => v.toFixed(2)}
          />
          <Slider
            id="linreg-degree"
            label="Polynomial degree"
            value={degree}
            min={1}
            max={9}
            step={1}
            onChange={(d) => {
              setDegree(d)
              if (solver === 'gd') resetGD(d)
            }}
            help="Degree 1 = straight line. High degree on few points over-fits!"
          />
          <Slider
            id="linreg-lambda"
            label="L2 Ridge penalty (λ)"
            value={lambda}
            min={0}
            max={5}
            step={0.05}
            onChange={setLambda}
            format={(v) => v.toFixed(2)}
            help="Shrinks large weights (except the intercept) to tame wiggles."
          />
          <Segmented
            id="linreg-solver"
            label="Solver"
            value={solver}
            options={[
              { value: 'closed', label: 'Closed-form' },
              { value: 'gd', label: 'Gradient descent' },
            ]}
            onChange={(m) => {
              setSolver(m)
              setPlaying(false)
            }}
          />
          {solver === 'gd' && (
            <>
              <Slider
                id="linreg-lr"
                label="Learning rate"
                value={lr}
                min={0.02}
                max={0.45}
                step={0.02}
                onChange={setLr}
                format={(v) => v.toFixed(2)}
              />
              <div className="control-row">
                <button type="button" className="btn btn-primary" id="linreg-play" onClick={() => setPlaying((p) => !p)}>
                  {playing ? <PauseIcon /> : <PlayIcon />} {playing ? 'Pause' : 'Play'}
                </button>
                <button type="button" className="btn" id="linreg-step" onClick={() => stepGD(1)} disabled={playing}>
                  <StepIcon /> Step
                </button>
                <button type="button" className="btn btn-ghost" id="linreg-reset-gd" onClick={() => resetGD(degree)}>
                  <ResetIcon /> Reset
                </button>
              </div>
            </>
          )}
          <Toggle id="linreg-residuals" label="Show residual lines" checked={showResiduals} onChange={setShowResiduals} />
          <div className="control-row">
            <button
              type="button"
              className="btn"
              id="linreg-shuffle"
              onClick={() => {
                const sd = randomSeed()
                setSeed(sd)
                regenerate(shape, count, noise, sd)
              }}
            >
              <ShuffleIcon /> New data
            </button>
          </div>
          <hr className="divider" />
          <div className="stats">
            <Stat label="MSE" value={stats.mse.toFixed(2)} />
            <Stat label="RMSE" value={stats.rmse.toFixed(2)} />
            <Stat label="R²" value={stats.r2.toFixed(3)} />
          </div>
        </>
      }
      how={
        <>
          <p>
            Linear regression chooses weights <M>{'\\mathbf{w}'}</M> to minimize the average squared length of the vertical orange
            bars (the <strong>residuals</strong>).
          </p>
          <p>
            By feeding powers of the normalized input <M>{'[1, u, u^2, \\dots, u^d]'}</M> where <M>{'u = x/5'}</M>, the same
            linear solver can fit smooth curves. With many degrees of freedom and few points, the curve chases noise —{' '}
            <strong>over-fitting</strong>. Adding a Ridge (L2) penalty discourages huge opposing weights.
          </p>
          <Callout>
            <span>
              <strong>Try it:</strong> choose <em>Sine wave</em> with <code>12</code> points and drag polynomial degree up to{' '}
              <code>9</code>. Watch the wild swings between points — then slide L2 Ridge <M>{'\\lambda'}</M> up to{' '}
              <code>0.30</code> to smooth it back out!
            </span>
          </Callout>
        </>
      }
      math={
        <>
          <InteractiveFormula
            title="The score we try to make as small as possible"
            tokens={[
              { id: 'j', story: 'Total oops score', tex: 'J(\\mathbf{w})', label: 'What the computer minimizes', mlTerm: 'Ridge objective (J)', meaning: 'Big oops gaps plus a penalty for making the line too wavy.', value: (stats.mse + (lambda / Math.max(1, points.length)) * activeWeights.slice(1).reduce((s, w) => s + w * w, 0)).toFixed(3), tone: 'a' },
              { id: 'eq', story: '=', tex: '=', interactive: false },
              { id: 'mse', story: 'Average oops²', tex: '\\text{MSE}', label: 'Squared vertical gaps', mlTerm: 'Mean Squared Error', meaning: 'Measure every orange gap, square it (so negatives don’t cancel), then average them.', value: stats.mse.toFixed(3), tone: 'b' },
              { id: 'plus', story: '+', tex: '+', interactive: false },
              { id: 'lam', story: 'Calm-down leash', tex: '\\frac{\\lambda}{n}', label: 'Wiggle control slider', mlTerm: 'L2 Penalty (λ / n)', meaning: `Higher λ = ${lambda.toFixed(2)} gently pulls steep weights back toward calm smooth lines.`, value: (lambda / Math.max(1, points.length)).toFixed(3), tone: 'c' },
              { id: 'w2', story: 'How steep the curve is', tex: '\\sum_{j=1}^{d} w_j^2', label: 'Size of all curve weights', mlTerm: 'Squared weights (‖w‖²)', meaning: `Using degree ${degree}. We leave the base height w₀ = ${activeWeights[0]?.toFixed(2) ?? '0'} free so the line can sit anywhere.`, value: activeWeights.slice(1).reduce((s, w) => s + w * w, 0).toFixed(2), tone: 'd' },
            ]}
            substitutedTex={`J = ${stats.mse.toFixed(3)} + \\frac{${lambda.toFixed(2)}}{${points.length}} \\cdot ${activeWeights.slice(1).reduce((s, w) => s + w * w, 0).toFixed(2)}`}
          />
          <Formula tex={'\\mathbf{w}^* = (X^\\top X + \\lambda I\')^{-1} X^\\top \\mathbf{y}'} caption="Shortcut formula that finds the exact best curve in one shot!" />
        </>
      }
      footer={
        <>
          <StoryCheck
            path="/learn/linear-regression"
            experimentTitle="Make Mochi dizzy with overfitting — then fix it!"
            experimentPrompt="Set Points to 12 and drag Polynomial degree up to 9. Notice the wild rollercoaster between dots! Then slowly raise L2 Ridge penalty λ to calm it back down."
            liveReaction={
              degree >= 7 && lambda < 0.05
                ? `Whoa! Degree ${degree} with no leash — Mochi is getting dizzy from all those wild wiggles!`
                : `Fit quality R² = ${stats.r2.toFixed(2)} (1.00 = perfect guess, 0.00 = just guessing average).`
            }
          />
          <LessonNav currentPath="/learn/linear-regression" />
        </>
      }
    />
  )
}
