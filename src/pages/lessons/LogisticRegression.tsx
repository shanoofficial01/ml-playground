import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { LessonLayout } from '../../components/LessonLayout'
import { Plot2D } from '../../components/Plot2D'
import { Formula, M } from '../../components/Formula'
import { InteractiveFormula } from '../../components/InteractiveFormula'
import { CatStoryPlayer } from '../../components/CatStoryPlayer'
import { LessonNav, StoryCheck } from '../../components/StoryCheck'
import { MiniChart } from '../../components/MiniChart'
import { Callout, Legend, Segmented, Select, Slider, Stat } from '../../components/ui'
import { PauseIcon, PlayIcon, ResetIcon, ShuffleIcon, StepIcon } from '../../components/icons'
import { CLASS_HEX, INK, INK_3, LINE, divergingColor, type RGB } from '../../lib/colors'
import { drawContourSegments, extractContours } from '../../lib/contour'
import { makeClassification, trainTestSplit, type Point } from '../../lib/datasets'
import { randomSeed } from '../../lib/rng'

type FeatureMode = 'linear' | 'quad' | 'rich'
type BinaryDataset = 'blobs' | 'moons' | 'circles' | 'xor'

const DATASET_OPTIONS: { value: BinaryDataset; label: string }[] = [
  { value: 'blobs', label: 'Two blobs' },
  { value: 'moons', label: 'Moons' },
  { value: 'circles', label: 'Circles' },
  { value: 'xor', label: 'XOR' },
]

function sigmoid(z: number): number {
  if (z > 30) return 1
  if (z < -30) return 0
  return 1 / (1 + Math.exp(-z))
}

function mapFeatures(x: number, y: number, mode: FeatureMode): number[] {
  const u = x / 5
  const v = y / 5
  if (mode === 'linear') return [1, u, v]
  if (mode === 'quad') return [1, u, v, u * u, v * v, u * v]
  return [1, u, v, u * u, v * v, u * v, Math.sin(x * 0.7), Math.sin(y * 0.7)]
}

function dot(w: number[], f: number[]): number {
  let s = 0
  for (let i = 0; i < w.length; i++) s += w[i] * f[i]
  return s
}

function initWeights(mode: FeatureMode): number[] {
  const d = mapFeatures(0, 0, mode).length
  const w = new Array<number>(d).fill(0)
  // Small asymmetric seed so the initial boundary is visible right away.
  if (d > 1) w[1] = 0.25
  if (d > 2) w[2] = -0.15
  return w
}

function SigmoidPanel({ points, weights, featureMode }: { points: Point[]; weights: number[]; featureMode: FeatureMode }) {
  const W = 320
  const H = 112
  const padL = 32
  const padR = 12
  const padT = 10
  const padB = 20
  const iw = W - padL - padR
  const ih = H - padT - padB
  const zMin = -6
  const zMax = 6

  const sx = (z: number) => padL + ((Math.max(zMin, Math.min(zMax, z)) - zMin) / (zMax - zMin)) * iw
  const sy = (p: number) => padT + (1 - p) * ih

  let curve = ''
  for (let i = 0; i <= 80; i++) {
    const z = zMin + (i / 80) * (zMax - zMin)
    curve += i === 0 ? `M ${sx(z).toFixed(1)} ${sy(sigmoid(z)).toFixed(1)}` : ` L ${sx(z).toFixed(1)} ${sy(sigmoid(z)).toFixed(1)}`
  }

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      style={{ width: '100%', height: 'auto', display: 'block', background: 'var(--paper)', border: '1px solid var(--line)', borderRadius: 'var(--r-md)' }}
      aria-label="Sigmoid curve showing training points"
    >
      <line x1={padL} x2={W - padR} y1={sy(0.5)} y2={sy(0.5)} stroke={LINE} strokeDasharray="3 3" />
      <line x1={sx(0)} x2={sx(0)} y1={padT} y2={padT + ih} stroke={LINE} strokeDasharray="3 3" />
      <text x={padL - 5} y={sy(1) + 4} textAnchor="end" fontSize="9" fill={INK_3} fontFamily="JetBrains Mono, monospace">1</text>
      <text x={padL - 5} y={sy(0.5) + 3} textAnchor="end" fontSize="9" fill={INK_3} fontFamily="JetBrains Mono, monospace">.5</text>
      <text x={padL - 5} y={sy(0) + 3} textAnchor="end" fontSize="9" fill={INK_3} fontFamily="JetBrains Mono, monospace">0</text>
      <text x={sx(0)} y={H - 5} textAnchor="middle" fontSize="9" fill={INK_3} fontFamily="JetBrains Mono, monospace">z = 0</text>
      <path d={curve} fill="none" stroke={INK} strokeWidth={2} />
      {points.slice(0, 120).map((p, i) => {
        const z = dot(weights, mapFeatures(p.x, p.y, featureMode))
        return <circle key={i} cx={sx(z)} cy={sy(sigmoid(z))} r={2.8} fill={CLASS_HEX[p.label]} opacity={0.78} />
      })}
    </svg>
  )
}

export default function LogisticRegression() {
  const [dataset, setDataset] = useState<BinaryDataset>('circles')
  const [noise, setNoise] = useState(0.2)
  const [seed, setSeed] = useState(4)
  const [featureMode, setFeatureMode] = useState<FeatureMode>('quad')
  const [lr, setLr] = useState(1.2)
  const [l2, setL2] = useState(0.01)
  const [brush, setBrush] = useState(0)
  const [extra, setExtra] = useState<Point[]>([])
  const [playing, setPlaying] = useState(false)

  const weightsRef = useRef<number[]>(initWeights('quad'))
  const lossHistRef = useRef<number[]>([])
  const stepsRef = useRef(0)
  const [, setTick] = useState(0)

  const { train, test } = useMemo(() => {
    const data = makeClassification(dataset, { n: 220, noise, seed })
    return trainTestSplit(data, 0.25)
  }, [dataset, noise, seed])
  const trainAll = useMemo(() => [...train, ...extra], [train, extra])

  const resetWeights = useCallback((mode = featureMode) => {
    setPlaying(false)
    weightsRef.current = initWeights(mode)
    lossHistRef.current = []
    stepsRef.current = 0
    setTick((t) => t + 1)
  }, [featureMode])

  const stepGD = useCallback(
    (steps = 1) => {
      if (!trainAll.length) return
      const w = weightsRef.current
      const d = w.length
      const n = trainAll.length
      for (let s = 0; s < steps; s++) {
        const g = new Array<number>(d).fill(0)
        let loss = 0
        for (const pt of trainAll) {
          const f = mapFeatures(pt.x, pt.y, featureMode)
          const p = sigmoid(dot(w, f))
          const pc = Math.min(1 - 1e-7, Math.max(1e-7, p))
          loss += pt.label ? -Math.log(pc) : -Math.log(1 - pc)
          const diff = (p - pt.label) / n
          for (let i = 0; i < d; i++) g[i] += diff * f[i]
        }
        for (let i = 0; i < d; i++) {
          const reg = i === 0 ? 0 : l2 * w[i]
          w[i] -= lr * (g[i] + reg)
        }
        stepsRef.current += 1
        if (lossHistRef.current.length < 400) lossHistRef.current.push(loss / n)
      }
      setTick((t) => t + 1)
    },
    [trainAll, featureMode, lr, l2],
  )

  useEffect(() => {
    if (!playing) return
    let raf = 0
    const loop = () => {
      stepGD(4)
      if (stepsRef.current >= 400) {
        setPlaying(false)
        return
      }
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [playing, stepGD])

  const weights = weightsRef.current
  const metrics = useMemo(() => {
    const evalSet = (pts: Point[]) => {
      if (!pts.length) return { acc: 0, loss: 0 }
      let ok = 0
      let loss = 0
      for (const pt of pts) {
        const p = sigmoid(dot(weights, mapFeatures(pt.x, pt.y, featureMode)))
        if ((p >= 0.5 ? 1 : 0) === pt.label) ok++
        const pc = Math.min(1 - 1e-7, Math.max(1e-7, p))
        loss += pt.label ? -Math.log(pc) : -Math.log(1 - pc)
      }
      return { acc: ok / pts.length, loss: loss / pts.length }
    }
    return { train: evalSet(trainAll), test: evalSet(test) }
  }, [trainAll, test, weights, featureMode, stepsRef.current])

  const background = useMemo(
    () => (x: number, y: number): RGB => {
      const p = sigmoid(dot(weights, mapFeatures(x, y, featureMode)))
      return divergingColor(2 * p - 1, 0.56)
    },
    [weights, featureMode, stepsRef.current],
  )

  const boundarySegs = useMemo(
    () => extractContours((x, y) => dot(weights, mapFeatures(x, y, featureMode)), [-6, 6], 0, 48),
    [weights, featureMode, stepsRef.current],
  )

  return (
    <LessonLayout
      title="Logistic Regression"
      lede="Turn clues about Mochi into a 0%–100% purr mood meter using the smooth S-shaped Sigmoid curve, then train the boundary by punishing confident mistakes!"
      story={
        <CatStoryPlayer
          topic="logistic-regression"
          live={{ acc: metrics.test.acc, mode: featureMode }}
          liveBadge={`Test guess right: ${(metrics.test.acc * 100).toFixed(0)}%`}
        />
      }
      visual={
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <Plot2D
            id="logreg-plot"
            points={[...trainAll, ...test]}
            background={background}
            backgroundResolution={70}
            pointStyle={(_p, i) => (i >= trainAll.length ? { hollow: true, radius: 4 } : {})}
            onPointerDown={(w) => setExtra((ex) => [...ex, { ...w, label: brush }])}
            draw={(ctx, v) => {
              drawContourSegments(ctx, v.px, v.py, boundarySegs, INK, 2.5)
            }}
            hint="Click to add a point of the active class"
          />
          <Legend
            items={[
              { color: CLASS_HEX[0], label: 'Class 0 (orange)' },
              { color: CLASS_HEX[1], label: 'Class 1 (blue)' },
              { color: '#7f8993', label: 'Test points (hollow)', hollow: true },
              { color: INK, label: 'p = 0.5 boundary' },
            ]}
          />
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12 }}>
            <div>
              <div className="field-label" style={{ marginBottom: 6 }}>
                <span>Sigmoid & logits</span>
                <span className="muted" style={{ fontSize: '0.75rem' }}>σ(z)</span>
              </div>
              <SigmoidPanel points={trainAll} weights={weights} featureMode={featureMode} />
            </div>
            <div>
              <div className="field-label" style={{ marginBottom: 6 }}>
                <span>Cross-entropy loss</span>
                <span className="field-value">{stepsRef.current} steps</span>
              </div>
              <MiniChart
                series={[{ label: 'Loss', color: CLASS_HEX[0], values: lossHistRef.current }]}
                height={112}
                yMin={0}
                xLabel="Step"
                emptyText="Press Play to train"
              />
            </div>
          </div>
        </div>
      }
      controls={
        <>
          <Select
            id="logreg-dataset"
            label="Dataset"
            value={dataset}
            options={DATASET_OPTIONS}
            onChange={(d) => {
              setDataset(d)
              setExtra([])
              resetWeights(featureMode)
            }}
          />
          <Slider id="logreg-noise" label="Noise" value={noise} min={0} max={0.7} step={0.05} onChange={setNoise} format={(v) => v.toFixed(2)} />
          <Select
            id="logreg-features"
            label="Feature expansion"
            value={featureMode}
            options={[
              { value: 'linear', label: 'Linear (x₁, x₂)' },
              { value: 'quad', label: 'Quadratic (+ x₁², x₂², x₁x₂)' },
              { value: 'rich', label: 'Rich (+ sin x₁, sin x₂)' },
            ]}
            onChange={(m) => {
              setFeatureMode(m)
              resetWeights(m)
            }}
            help="Adding non-linear features lets a linear model draw curved boundaries."
          />
          <Slider id="logreg-lr" label="Learning rate" value={lr} min={0.1} max={4} step={0.1} onChange={setLr} format={(v) => v.toFixed(1)} />
          <Slider id="logreg-l2" label="L2 penalty (λ)" value={l2} min={0} max={0.2} step={0.005} onChange={setL2} format={(v) => v.toFixed(3)} />
          <Segmented
            id="logreg-brush"
            label="Class for clicked points"
            value={brush}
            options={[
              { value: 0, label: 'Class 0' },
              { value: 1, label: 'Class 1' },
            ]}
            onChange={setBrush}
          />
          <div className="control-row">
            <button type="button" className="btn btn-primary" id="logreg-play" onClick={() => setPlaying((p) => !p)}>
              {playing ? <PauseIcon /> : <PlayIcon />} {playing ? 'Pause' : 'Play'}
            </button>
            <button type="button" className="btn" id="logreg-step" onClick={() => stepGD(1)} disabled={playing}>
              <StepIcon /> Step
            </button>
            <button type="button" className="btn" id="logreg-converge" onClick={() => stepGD(150)} disabled={playing}>
              +150 steps
            </button>
          </div>
          <div className="control-row">
            <button type="button" className="btn btn-ghost" id="logreg-reset" onClick={() => resetWeights()}>
              <ResetIcon /> Reset
            </button>
            <button type="button" className="btn btn-ghost" id="logreg-shuffle" onClick={() => { setSeed(randomSeed()); setExtra([]) }}>
              <ShuffleIcon /> New data
            </button>
          </div>
          <hr className="divider" />
          <div className="stats">
            <Stat label="Loss" value={metrics.train.loss.toFixed(3)} />
            <Stat label="Train acc." value={`${(metrics.train.acc * 100).toFixed(1)}%`} />
            <Stat label="Test acc." value={`${(metrics.test.acc * 100).toFixed(1)}%`} />
          </div>
        </>
      }
      how={
        <>
          <p>
            Despite its name, logistic regression is a <strong>classifier</strong>. It computes a weighted sum{' '}
            <M>{'z = \\mathbf{w}^\\top \\mathbf{x}'}</M> and squashes it through the sigmoid function into <M>{'(0, 1)'}</M>.
          </p>
          <p>
            In the <em>Sigmoid & logits</em> chart below the plot, each dot is a training point placed at its score{' '}
            <M>{'z'}</M>. Training pushes orange points to the left flat tail (<M>{'p \\approx 0'}</M>) and blue points to the
            right (<M>{'p \\approx 1'}</M>).
          </p>
          <Callout>
            <span>
              <strong>Try it:</strong> switch Features to <em>Linear</em> on the Circles dataset and hit <code>+150 steps</code>.
              A straight line can never separate nested rings! Now switch to <em>Quadratic</em> and watch it snap cleanly around the
              inner circle.
            </span>
          </Callout>
        </>
      }
      math={
        <>
          <InteractiveFormula
            title="Mochi’s 0%–100% purr mood meter"
            tokens={[
              { id: 'p', story: 'Purr chance', tex: '\\hat{p}(\\mathbf{x})', label: 'Yes / Blue probability', mlTerm: 'Predicted probability (p̂)', meaning: 'How sure the model is that this spot belongs to Class 1 (blue).', value: `${(sigmoid(dot(weights, mapFeatures(0, 0, featureMode))) * 100).toFixed(1)}% at (0,0)`, tone: 'b' },
              { id: 'eq', story: '=', tex: '=', interactive: false },
              { id: 'sig', story: 'S-curve squeezer', tex: '\\sigma(z)', label: 'Turns any score into 0%–100%', mlTerm: 'Sigmoid σ(z) = 1/(1+e⁻ᶻ)', meaning: 'Squishes giant positive scores near 100% and giant negative scores near 0%.', tone: 'c' },
              { id: 'sep', story: 'of', tex: ',\\; z =', interactive: false },
              { id: 'z', story: 'Clue score', tex: '\\mathbf{w}^\\top \\phi(\\mathbf{x})', label: 'Weighted sum of clues', mlTerm: 'Logit (z)', meaning: `Adds up ${weights.length} clues (${featureMode}). Where score = 0, the chance is 50/50!`, value: `base=${weights[0]?.toFixed(2) ?? '0'}`, tone: 'a' },
            ]}
            substitutedTex={`\\hat{p}(0,0) = \\sigma(${dot(weights, mapFeatures(0, 0, featureMode)).toFixed(2)}) = ${sigmoid(dot(weights, mapFeatures(0, 0, featureMode))).toFixed(3)}`}
          />
          <Formula tex={'L = -\\frac{1}{n}\\sum [y_i\\log\\hat{p}_i + (1-y_i)\\log(1-\\hat{p}_i)]'} caption="Cross-Entropy: shouts extra loudly if Mochi is 99% sure and wrong!" />
        </>
      }
      footer={
        <>
          <StoryCheck
            path="/learn/logistic-regression"
            experimentTitle="Trap a straight line inside a ring!"
            experimentPrompt="Pick Circles with Feature expansion = Linear and press +150 steps — watch a straight line fail! Then switch to Quadratic (+ x₁², x₂²) and watch it wrap cleanly around the circle."
            liveReaction={
              (dataset === 'circles' || dataset === 'xor') && featureMode === 'linear'
                ? `Mochi can’t draw a circle with one straight stick — try Quadratic features!`
                : `Test accuracy is ${(metrics.test.acc * 100).toFixed(1)}% with ${featureMode} clues.`
            }
          />
          <LessonNav currentPath="/learn/logistic-regression" />
        </>
      }
    />
  )
}
