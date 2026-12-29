import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { LessonLayout } from '../../components/LessonLayout'
import { Plot2D } from '../../components/Plot2D'
import { Formula, M } from '../../components/Formula'
import { InteractiveFormula } from '../../components/InteractiveFormula'
import { LessonNav, MasteryCard } from '../../components/MasteryCard'
import { Callout, Legend, Segmented, Select, Slider, Stat } from '../../components/ui'
import { PauseIcon, PlayIcon, ResetIcon, ShuffleIcon, StepIcon } from '../../components/icons'
import { CLASS_HEX, INK, divergingColor, type RGB } from '../../lib/colors'
import { drawContourSegments, extractContours } from '../../lib/contour'
import { makeClassification, trainTestSplit, type Point } from '../../lib/datasets'
import { SVM as SVMSolver, type KernelKind } from '../../lib/models/svm'
import { randomSeed } from '../../lib/rng'

type BinaryDataset = 'blobs' | 'moons' | 'circles' | 'xor'

export default function SVM() {
  const [dataset, setDataset] = useState<BinaryDataset>('blobs')
  const [noise, setNoise] = useState(0.2)
  const [seed, setSeed] = useState(9)
  const [kernel, setKernel] = useState<KernelKind>('linear')
  const [cExp, setCExp] = useState(0.4) // 10^0.4 ≈ 2.5
  const [gamma, setGamma] = useState(1.2)
  const [brush, setBrush] = useState(0)
  const [extra, setExtra] = useState<Point[]>([])
  const [playing, setPlaying] = useState(false)
  const [, setTick] = useState(0)

  const C = Math.pow(10, cExp)

  const { train, test } = useMemo(() => {
    const data = makeClassification(dataset, { n: 140, noise, seed })
    return trainTestSplit(data, 0.25)
  }, [dataset, noise, seed])
  const trainAll = useMemo(() => [...train, ...extra], [train, extra])

  const svmRef = useRef<SVMSolver>(new SVMSolver(trainAll, { kernel, C, gamma }))

  const rebuild = useCallback(
    (pts = trainAll, k = kernel, c = C, g = gamma, autoSolve = true) => {
      const m = new SVMSolver(pts, { kernel: k, C: c, gamma: g })
      if (autoSolve) m.solve(160)
      svmRef.current = m
      setPlaying(false)
      setTick((t) => t + 1)
    },
    [trainAll, kernel, C, gamma],
  )

  useEffect(() => {
    rebuild(trainAll, kernel, C, gamma, true)
  }, [trainAll, kernel, C, gamma, rebuild])

  useEffect(() => {
    if (!playing) return
    let raf = 0
    let last = 0
    const loop = (now: number) => {
      if (now - last >= 55) {
        last = now
        const changed = svmRef.current.step(2)
        setTick((t) => t + 1)
        if (changed === 0 || svmRef.current.passesDone >= 160) {
          setPlaying(false)
          return
        }
      }
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [playing])

  const model = svmRef.current
  const svSet = useMemo(() => new Set(model.supportVectorIndices()), [model, model.passesDone])
  const trainAcc = model.accuracy(trainAll)
  const testAcc = model.accuracy(test)
  const margin = model.marginWidth()

  const background = useMemo(
    () => (x: number, y: number): RGB => {
      const score = model.decision(x, y)
      return divergingColor(Math.tanh(score * 0.9), 0.5)
    },
    [model, model.passesDone],
  )

  const contours = useMemo(() => {
    const fn = (x: number, y: number) => model.decision(x, y)
    return {
      zero: extractContours(fn, [-6, 6], 0, 48),
      pos: extractContours(fn, [-6, 6], 1, 48),
      neg: extractContours(fn, [-6, 6], -1, 48),
    }
  }, [model, model.passesDone])

  return (
    <LessonLayout
      title="Support Vector Machines"
      lede="Instead of accepting any separating boundary, an SVM finds the widest possible street between classes — supported only by the closest points."
      visual={
        <>
          <Plot2D
            id="svm-plot"
            points={[...trainAll, ...test]}
            background={background}
            backgroundResolution={64}
            pointStyle={(_p, i) => {
              if (i >= trainAll.length) return { hollow: true, radius: 4 }
              if (svSet.has(i)) return { radius: 6, stroke: INK }
              return { radius: 4.2, alpha: 0.78 }
            }}
            onPointerDown={(w) => setExtra((ex) => [...ex, { ...w, label: brush }])}
            draw={(ctx, v) => {
              drawContourSegments(ctx, v.px, v.py, contours.pos, 'rgba(29,40,54,0.48)', 1.5, [5, 5])
              drawContourSegments(ctx, v.px, v.py, contours.neg, 'rgba(29,40,54,0.48)', 1.5, [5, 5])
              drawContourSegments(ctx, v.px, v.py, contours.zero, INK, 2.6)
            }}
            drawOver={(ctx, v) => {
              ctx.save()
              ctx.strokeStyle = INK
              ctx.lineWidth = 1.8
              for (const i of svSet) {
                const p = trainAll[i]
                if (!p) continue
                ctx.beginPath()
                ctx.arc(v.px(p.x), v.py(p.y), 9.2, 0, Math.PI * 2)
                ctx.stroke()
              }
              ctx.restore()
            }}
            hint="Click to add a point · Rings highlight support vectors"
          />
          <Legend
            items={[
              { color: CLASS_HEX[0], label: 'Class −1 (orange)' },
              { color: CLASS_HEX[1], label: 'Class +1 (blue)' },
              { color: INK, label: 'Support vectors (ringed)', hollow: true },
              { color: INK, label: 'Boundary (solid) & margin ±1 (dashed)' },
            ]}
          />
        </>
      }
      controls={
        <>
          <Select
            id="svm-dataset"
            label="Dataset"
            value={dataset}
            options={[
              { value: 'blobs', label: 'Two blobs' },
              { value: 'moons', label: 'Moons' },
              { value: 'circles', label: 'Circles' },
              { value: 'xor', label: 'XOR' },
            ]}
            onChange={(d) => {
              setDataset(d)
              setExtra([])
            }}
          />
          <Slider id="svm-noise" label="Noise" value={noise} min={0} max={0.65} step={0.05} onChange={setNoise} format={(v) => v.toFixed(2)} />
          <Segmented
            id="svm-kernel"
            label="Kernel"
            value={kernel}
            options={[
              { value: 'linear', label: 'Linear' },
              { value: 'rbf', label: 'RBF (curved)' },
            ]}
            onChange={setKernel}
          />
          <Slider
            id="svm-c"
            label="C (penalty for errors)"
            value={cExp}
            min={-1.3}
            max={1.7}
            step={0.1}
            onChange={setCExp}
            format={(e) => {
              const val = Math.pow(10, e)
              return val < 1 ? val.toFixed(2) : val.toFixed(1)
            }}
            help="Low C → wider soft margin. High C → stricter, narrower margin."
          />
          {kernel === 'rbf' && (
            <Slider
              id="svm-gamma"
              label="γ (RBF sharpness)"
              value={gamma}
              min={0.1}
              max={5}
              step={0.1}
              onChange={setGamma}
              format={(v) => v.toFixed(1)}
              help="Higher γ makes each support vector's influence more local."
            />
          )}
          <Segmented
            id="svm-brush"
            label="Class for clicked points"
            value={brush}
            options={[
              { value: 0, label: 'Class −1' },
              { value: 1, label: 'Class +1' },
            ]}
            onChange={setBrush}
          />
          <div className="control-row">
            <button type="button" className="btn btn-primary" id="svm-play" onClick={() => {
              if (!playing && model.passesDone === 0) setPlaying(true)
              else if (playing) setPlaying(false)
              else {
                rebuild(trainAll, kernel, C, gamma, false)
                setPlaying(true)
              }
            }}>
              {playing ? <PauseIcon /> : <PlayIcon />} {playing ? 'Pause' : 'Animate SMO'}
            </button>
            <button type="button" className="btn" id="svm-step" onClick={() => { model.step(1); setTick((t) => t + 1) }} disabled={playing}>
              <StepIcon /> Step
            </button>
          </div>
          <div className="control-row">
            <button type="button" className="btn btn-ghost" id="svm-reset" onClick={() => rebuild(trainAll, kernel, C, gamma, false)}>
              <ResetIcon /> Reset α=0
            </button>
            <button type="button" className="btn btn-ghost" id="svm-shuffle" onClick={() => { setSeed(randomSeed()); setExtra([]) }}>
              <ShuffleIcon /> New data
            </button>
          </div>
          <hr className="divider" />
          <div className="stats">
            <Stat label="Support vec." value={svSet.size} />
            <Stat label="Margin" value={margin !== null ? margin.toFixed(2) : 'curved'} />
            <Stat label="Train acc." value={`${(trainAcc * 100).toFixed(1)}%`} />
            <Stat label="Test acc." value={`${(testAcc * 100).toFixed(1)}%`} />
          </div>
        </>
      }
      how={
        <>
          <p>
            A Support Vector Machine solves for a boundary <M>{'f(\\mathbf{x}) = 0'}</M> that keeps the dashed margins{' '}
            <M>{'f(\\mathbf{x}) = \\pm 1'}</M> as far apart as possible. Points inside the street or on the wrong side incur a
            penalty weighted by <strong>C</strong>.
          </p>
          <p>
            Notice that only the circled <strong>support vectors</strong> (<M>{'\\alpha_i > 0'}</M>) determine the boundary.
            With the <strong>RBF kernel</strong>, distances are measured in a similarity space so the SVM effortlessly wraps
            around moons, spirals, and nested circles.
          </p>
          <Callout>
            <span>
              <strong>Try it:</strong> switch to <em>Circles</em> with the <em>RBF</em> kernel, then slide{' '}
              <M>{'\\gamma'}</M> from <code>0.3</code> up to <code>5.0</code>. Watch the boundary shrink into tight islands
              around every training point — classic over-fitting!
            </span>
          </Callout>
        </>
      }
      math={
        <>
          <p>Soft-margin SVM primal objective (hinge loss + max margin):</p>
          <Formula tex={'\\min_{\\mathbf{w},b}\\; \\tfrac{1}{2}\\|\\mathbf{w}\\|^2 + C \\sum_{i=1}^n \\max\\big(0,\\; 1 - y_i(\\mathbf{w}^\\top \\mathbf{x}_i + b)\\big)'} />
          <InteractiveFormula
            title="Dual kernel decision function"
            tokens={[
              { id: 'fx', tex: 'f(\\mathbf{x})', label: 'Signed margin score', meaning: 'Boundary sits at 0; dashed margins sit at ±1.', value: margin !== null ? `width ${margin.toFixed(2)}` : 'RBF curved', tone: 'c' },
              { id: 'eq', tex: '=', interactive: false },
              { id: 'sv', tex: '\\sum_{i \\in SV}', label: 'Support vectors only', meaning: 'Every other point has αᵢ = 0 and has zero effect on the boundary.', value: `${svSet.size} / ${trainAll.length} pts`, tone: 'a' },
              { id: 'ay', tex: '\\alpha_i y_i', label: 'Dual weight × label', meaning: `Bounded by penalty C = ${C < 1 ? C.toFixed(2) : C.toFixed(1)}. Higher C permits less margin slack.`, value: `C=${C < 1 ? C.toFixed(2) : C.toFixed(1)}`, tone: 'd' },
              { id: 'k', tex: kernel === 'rbf' ? 'K_{\\text{RBF}}(\\mathbf{x}_i,\\mathbf{x})' : '\\mathbf{x}_i^\\top \\mathbf{x}', label: kernel === 'rbf' ? 'RBF similarity kernel' : 'Linear dot product', meaning: kernel === 'rbf' ? `exp(−γ‖xᵢ − x‖²) with γ = ${gamma.toFixed(1)}. Higher γ = tighter islands.` : 'Measures projection onto the separating normal vector.', value: kernel === 'rbf' ? `γ=${gamma.toFixed(1)}` : 'linear', tone: 'b' },
              { id: 'b', tex: '+ b', label: 'Bias offset', meaning: 'Shifts the separating street away from the origin.', value: `b=${model.b.toFixed(2)}`, tone: 'ink' },
            ]}
            substitutedTex={kernel === 'rbf' ? `|SV|=${svSet.size},\\quad C=${C.toFixed(2)},\\quad \\gamma=${gamma.toFixed(1)},\\quad b=${model.b.toFixed(2)}` : `|SV|=${svSet.size},\\quad \\text{margin}=${margin !== null ? margin.toFixed(2) : '—'},\\quad b=${model.b.toFixed(2)}`}
          />
        </>
      }
      footer={
        <>
          <MasteryCard
            path="/learn/svm"
            missionTitle="Unlock curved boundaries with RBF"
            missionGoal="Switch to the RBF kernel on Circles or Moons and reach ≥ 92% test accuracy."
            missionDone={kernel === 'rbf' && (dataset === 'circles' || dataset === 'moons') && testAcc >= 0.92}
            missionStatus={`Kernel: ${kernel} · Dataset: ${dataset} · Test acc: ${(testAcc * 100).toFixed(1)}%`}
          />
          <LessonNav currentPath="/learn/svm" />
        </>
      }
    />
  )
}
