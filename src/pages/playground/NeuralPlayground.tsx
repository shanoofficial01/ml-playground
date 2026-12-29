import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Plot2D } from '../../components/Plot2D'
import { Formula, M } from '../../components/Formula'
import { InteractiveFormula } from '../../components/InteractiveFormula'
import { CatStoryPlayer } from '../../components/CatStoryPlayer'
import { LessonNav, StoryCheck } from '../../components/StoryCheck'
import { MiniChart } from '../../components/MiniChart'
import { Callout, Legend, Panel, Select, Slider, Stat } from '../../components/ui'
import { MinusIcon, PauseIcon, PlayIcon, PlusIcon, ResetIcon, ShuffleIcon, StepIcon } from '../../components/icons'
import { CLASS_HEX, classTint, divergingColor, mix, type RGB } from '../../lib/colors'
import {
  DATASET_LABELS,
  makeClassification,
  trainTestSplit,
  type ClassificationDataset,
  type Point,
} from '../../lib/datasets'
import { MLP, shuffledIndices, type Activation, type OptimizerKind } from '../../lib/nn/mlp'
import { randomSeed } from '../../lib/rng'
import './NeuralPlayground.css'

type FeatureId = 'x1' | 'x2' | 'x1sq' | 'x2sq' | 'x1x2' | 'sinx1' | 'sinx2'
type RegKind = 'none' | 'l1' | 'l2'

interface FeatureDef {
  id: FeatureId
  label: string
  fn: (x: number, y: number) => number
}

const FEATURES: FeatureDef[] = [
  { id: 'x1', label: 'x₁', fn: (x) => x / 5 },
  { id: 'x2', label: 'x₂', fn: (_x, y) => y / 5 },
  { id: 'x1sq', label: 'x₁²', fn: (x) => (x * x) / 25 },
  { id: 'x2sq', label: 'x₂²', fn: (_x, y) => (y * y) / 25 },
  { id: 'x1x2', label: 'x₁ · x₂', fn: (x, y) => (x * y) / 25 },
  { id: 'sinx1', label: 'sin(x₁)', fn: (x) => Math.sin(x) },
  { id: 'sinx2', label: 'sin(x₂)', fn: (_x, y) => Math.sin(y) },
]

const GRID_NODE = 22 // Per-neuron heatmap resolution (22×22 = 484 points)
const GRID_OUT = 60 // Output boundary resolution (60×60 = 3600 points)

function buildFeatureMatrix(points: Point[], active: FeatureDef[]): Float32Array {
  const k = active.length
  const X = new Float32Array(points.length * k)
  for (let i = 0; i < points.length; i++) {
    const p = points[i]
    for (let j = 0; j < k; j++) X[i * k + j] = active[j].fn(p.x, p.y)
  }
  return X
}

function buildGridFeatures(res: number, active: FeatureDef[], domain: [number, number] = [-6, 6]): Float32Array {
  const k = active.length
  const X = new Float32Array(res * res * k)
  const [lo, hi] = domain
  const step = (hi - lo) / res
  let idx = 0
  for (let j = 0; j < res; j++) {
    const y = hi - (j + 0.5) * step
    for (let i = 0; i < res; i++) {
      const x = lo + (i + 0.5) * step
      for (let f = 0; f < k; f++) X[idx++] = active[f].fn(x, y)
    }
  }
  return X
}

function paintHeatmap(canvas: HTMLCanvasElement | null, values: Float32Array, offset: number, stride: number, res: number, isSoftmax = false) {
  if (!canvas) return
  if (canvas.width !== res || canvas.height !== res) {
    canvas.width = res
    canvas.height = res
  }
  const ctx = canvas.getContext('2d')!
  const img = ctx.createImageData(res, res)
  let k = 0
  for (let i = 0; i < res * res; i++) {
    const v = values[i * stride + offset]
    let rgb: RGB
    if (isSoftmax) {
      rgb = mix([247, 244, 238], [48, 135, 111], Math.max(0, Math.min(1, v)))
    } else {
      rgb = divergingColor(Math.max(-1, Math.min(1, v)), 0.78)
    }
    img.data[k++] = rgb[0]
    img.data[k++] = rgb[1]
    img.data[k++] = rgb[2]
    img.data[k++] = 255
  }
  ctx.putImageData(img, 0, 0)
}

function FeatureThumb({ def }: { def: FeatureDef }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const vals = new Float32Array(20 * 20)
    const step = 12 / 20
    let idx = 0
    for (let j = 0; j < 20; j++) {
      const y = 6 - (j + 0.5) * step
      for (let i = 0; i < 20; i++) {
        const x = -6 + (i + 0.5) * step
        vals[idx++] = Math.tanh(def.fn(x, y) * 1.4)
      }
    }
    paintHeatmap(ref.current, vals, 0, 1, 20)
  }, [def])
  return <canvas ref={ref} width={20} height={20} />
}

function computeAccuracy(mlp: MLP, X: Float32Array, Y: Uint8Array, n: number, isMulti: boolean): number {
  if (!n) return 0
  const A = mlp.forwardBatch(X, n)
  const out = A[A.length - 1]
  const k = mlp.sizes[mlp.sizes.length - 1]
  let ok = 0
  for (let s = 0; s < n; s++) {
    if (isMulti) {
      let best = 0
      for (let c = 1; c < k; c++) if (out[s * k + c] > out[s * k + best]) best = c
      if (best === Y[s]) ok++
    } else {
      if ((out[s] >= 0.5 ? 1 : 0) === Y[s]) ok++
    }
  }
  return ok / n
}

export default function NeuralPlayground() {
  const [dataset, setDataset] = useState<ClassificationDataset>('spiral')
  const [noise, setNoise] = useState(0.16)
  const [splitPct, setSplitPct] = useState(75)
  const [seed, setSeed] = useState(12)
  const [activeFeatIds, setActiveFeatIds] = useState<FeatureId[]>(['x1', 'x2'])
  const [hidden, setHidden] = useState<number[]>([6, 4])
  const [activation, setActivation] = useState<Activation>('tanh')
  const [optimizer, setOptimizer] = useState<OptimizerKind>('adam')
  const [lr, setLr] = useState(0.03)
  const [regKind, setRegKind] = useState<RegKind>('none')
  const [regRate, setRegRate] = useState(0.003)
  const [batchSize, setBatchSize] = useState(20)
  const [playing, setPlaying] = useState(false)
  const [hoveredNode, setHoveredNode] = useState<{ l: number; i: number } | null>(null)
  const [probePt, setProbePt] = useState<{ x: number; y: number } | null>(null)
  const [epoch, setEpoch] = useState(0)
  const [trainLoss, setTrainLoss] = useState(0)
  const [testLoss, setTestLoss] = useState(0)
  const [trainAcc, setTrainAcc] = useState(0)
  const [testAcc, setTestAcc] = useState(0)
  const [lossHist, setLossHist] = useState<{ train: number[]; test: number[] }>({ train: [], test: [] })
  const [netVersion, setNetVersion] = useState(0)
  const [edges, setEdges] = useState<{ x1: number; y1: number; x2: number; y2: number; w: number; l: number; from: number; to: number }[]>([])

  const isMulti = dataset === 'gaussian3'
  const nOut = isMulti ? 3 : 1
  const activeFeats = useMemo(() => FEATURES.filter((f) => activeFeatIds.includes(f.id)), [activeFeatIds])
  const sizes = useMemo(() => [activeFeats.length, ...hidden, nOut], [activeFeats.length, hidden, nOut])

  const { train, test } = useMemo(() => {
    const data = makeClassification(dataset, { n: 260, noise, seed })
    return trainTestSplit(data, (100 - splitPct) / 100)
  }, [dataset, noise, seed, splitPct])

  const trainData = useMemo(() => ({
    X: buildFeatureMatrix(train, activeFeats),
    Y: Uint8Array.from(train.map((p) => p.label)),
    n: train.length,
  }), [train, activeFeats])

  const testData = useMemo(() => ({
    X: buildFeatureMatrix(test, activeFeats),
    Y: Uint8Array.from(test.map((p) => p.label)),
    n: test.length,
  }), [test, activeFeats])

  const nodeGridX = useMemo(() => buildGridFeatures(GRID_NODE, activeFeats), [activeFeats])
  const outGridX = useMemo(() => buildGridFeatures(GRID_OUT, activeFeats), [activeFeats])

  const mlpRef = useRef<MLP>(new MLP({ sizes, activation, output: isMulti ? 'softmax' : 'sigmoid', seed: 1 }))
  const outBufRef = useRef<Float32Array>(new Float32Array(GRID_OUT * GRID_OUT * nOut))
  const netCanvasRef = useRef<HTMLDivElement>(null)
  const nodeRefs = useRef<Map<string, HTMLCanvasElement>>(new Map())
  const [, setDrawTick] = useState(0)

  const paintAllCanvases = useCallback((mlp: MLP) => {
    // 1. Batched node activation heatmaps
    const nodeActs = mlp.forwardBatch(nodeGridX, GRID_NODE * GRID_NODE)
    for (let l = 0; l < mlp.sizes.length; l++) {
      const width = mlp.sizes[l]
      const act = nodeActs[l]
      const isOutputSoft = l === mlp.sizes.length - 1 && isMulti
      for (let i = 0; i < width; i++) {
        const c = nodeRefs.current.get(`${l}-${i}`) ?? null
        paintHeatmap(c, act, i, width, GRID_NODE, isOutputSoft)
      }
    }
    // 2. Batched output boundary field
    const outActs = mlp.forwardBatch(outGridX, GRID_OUT * GRID_OUT)
    const last = outActs[outActs.length - 1]
    outBufRef.current = new Float32Array(last.subarray(0, GRID_OUT * GRID_OUT * nOut))
  }, [nodeGridX, outGridX, isMulti, nOut])

  const syncMetrics = useCallback((mlp: MLP, nextEpoch: number, append: boolean) => {
    const tl = mlp.loss(trainData.X, trainData.Y, trainData.n)
    const vl = mlp.loss(testData.X, testData.Y, testData.n)
    const ta = computeAccuracy(mlp, trainData.X, trainData.Y, trainData.n, isMulti)
    const va = computeAccuracy(mlp, testData.X, testData.Y, testData.n, isMulti)
    setEpoch(nextEpoch)
    setTrainLoss(tl)
    setTestLoss(vl)
    setTrainAcc(ta)
    setTestAcc(va)
    if (append) {
      setLossHist((h) => ({
        train: [...h.train.slice(-299), tl],
        test: [...h.test.slice(-299), vl],
      }))
    }
  }, [trainData, testData, isMulti])

  const resetNetwork = useCallback((nextSizes = sizes, nextAct = activation, nextMulti = isMulti, seedOffset = 0) => {
    setPlaying(false)
    const mlp = new MLP({ sizes: nextSizes, activation: nextAct, output: nextMulti ? 'softmax' : 'sigmoid', seed: randomSeed() + seedOffset })
    mlpRef.current = mlp
    setLossHist({ train: [], test: [] })
    paintAllCanvases(mlp)
    syncMetrics(mlp, 0, true)
    setNetVersion((v) => v + 1)
    setDrawTick((t) => t + 1)
  }, [sizes, activation, isMulti, paintAllCanvases, syncMetrics])

  // Rebuild network when architecture, activation, dataset class count, or feature list changes.
  useEffect(() => {
    resetNetwork(sizes, activation, isMulti)
  }, [sizes, activation, isMulti]) // eslint-disable-line react-hooks/exhaustive-deps

  const runEpoch = useCallback(() => {
    const mlp = mlpRef.current
    const n = trainData.n
    const k = activeFeats.length
    const idx = shuffledIndices(n)
    const bs = Math.min(batchSize, n)
    const bx = new Float32Array(bs * k)
    const by = new Uint8Array(bs)
    const opts = {
      lr,
      optimizer,
      l1: regKind === 'l1' ? regRate : 0,
      l2: regKind === 'l2' ? regRate : 0,
    }
    for (let start = 0; start < n; start += bs) {
      const m = Math.min(bs, n - start)
      for (let s = 0; s < m; s++) {
        const src = idx[start + s]
        bx.set(trainData.X.subarray(src * k, src * k + k), s * k)
        by[s] = trainData.Y[src]
      }
      mlp.trainBatch(bx, by, m, opts)
    }
  }, [trainData, activeFeats.length, batchSize, lr, optimizer, regKind, regRate])

  const stepOneEpoch = useCallback(() => {
    runEpoch()
    const mlp = mlpRef.current
    paintAllCanvases(mlp)
    syncMetrics(mlp, epoch + 1, true)
    setNetVersion((v) => v + 1)
    setDrawTick((t) => t + 1)
  }, [runEpoch, paintAllCanvases, syncMetrics, epoch])

  useEffect(() => {
    if (!playing) return
    let raf = 0
    let localEpoch = epoch
    const loop = () => {
      const mlp = mlpRef.current
      const epochsPerFrame = dataset === 'spiral' ? 2 : 1
      for (let e = 0; e < epochsPerFrame; e++) {
        runEpoch()
        localEpoch++
      }
      paintAllCanvases(mlp)
      syncMetrics(mlp, localEpoch, true)
      setNetVersion((v) => v + 1)
      setDrawTick((t) => t + 1)
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [playing, runEpoch, paintAllCanvases, syncMetrics, dataset]) // eslint-disable-line react-hooks/exhaustive-deps

  // Recompute SVG Bézier weight lines whenever layout or weights update.
  useLayoutEffect(() => {
    const container = netCanvasRef.current
    if (!container) return
    const mlp = mlpRef.current
    const cr = container.getBoundingClientRect()
    const next: typeof edges = []
    for (let l = 0; l < mlp.numLayers; l++) {
      const nin = mlp.sizes[l]
      const nout = mlp.sizes[l + 1]
      const W = mlp.W[l]
      for (let j = 0; j < nout; j++) {
        const toEl = nodeRefs.current.get(`${l + 1}-${j}`)
        if (!toEl) continue
        const tr = toEl.getBoundingClientRect()
        const x2 = tr.left - cr.left + container.scrollLeft
        const y2 = tr.top - cr.top + tr.height / 2
        for (let i = 0; i < nin; i++) {
          const fromEl = nodeRefs.current.get(`${l}-${i}`)
          if (!fromEl) continue
          const fr = fromEl.getBoundingClientRect()
          const x1 = fr.right - cr.left + container.scrollLeft
          const y1 = fr.top - cr.top + fr.height / 2
          next.push({ x1, y1, x2, y2, w: W[j * nin + i], l, from: i, to: j })
        }
      }
    }
    setEdges(next)
  }, [netVersion, sizes])

  const background = useCallback(
    (x: number, y: number): RGB => {
      const i = Math.max(0, Math.min(GRID_OUT - 1, Math.floor(((x + 6) / 12) * GRID_OUT)))
      const j = Math.max(0, Math.min(GRID_OUT - 1, Math.floor(((6 - y) / 12) * GRID_OUT)))
      const buf = outBufRef.current
      const base = (j * GRID_OUT + i) * nOut
      if (isMulti) {
        let best = 0
        let bestP = buf[base]
        for (let c = 1; c < nOut; c++) {
          if (buf[base + c] > bestP) {
            bestP = buf[base + c]
            best = c
          }
        }
        return mix([247, 244, 238], classTint(best, 0.7), Math.max(0.18, bestP))
      }
      const p = buf[base] ?? 0.5
      return divergingColor(2 * p - 1, 0.58)
    },
    [isMulti, nOut],
  )

  const toggleFeature = (id: FeatureId) => {
    setActiveFeatIds((prev) => {
      if (prev.includes(id)) return prev.length > 1 ? prev.filter((x) => x !== id) : prev
      return [...prev, id]
    })
  }

  const updateLayerSize = (layerIdx: number, delta: number) => {
    setHidden((h) => h.map((sz, i) => (i === layerIdx ? Math.max(1, Math.min(8, sz + delta)) : sz)))
  }

  const hoverInfo = useMemo(() => {
    if (!hoveredNode) return null
    const { l, i } = hoveredNode
    if (l === 0) return { title: `Input: ${activeFeats[i]?.label ?? ''}`, bias: null }
    const mlp = mlpRef.current
    const b = mlp.b[l - 1]?.[i]
    const label = l === mlp.sizes.length - 1 ? `Output ${isMulti ? 'ABC'[i] : 'p'}` : `Hidden ${l}, Neuron ${i + 1}`
    return { title: label, bias: b ?? null }
  }, [hoveredNode, activeFeats, isMulti, netVersion]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <article className="page">
      <header className="page-head">
        <div className="eyebrow">Playground · Team of Kittens</div>
        <h1>Neural Network Playground</h1>
        <p className="lede">
          Stack layers of tiny helper kittens and watch every single neuron draw its own simple shape map — then team up to
          wrap around crazy spirals, circles, and XOR!
        </p>
      </header>

      <CatStoryPlayer
        topic="neural-network"
        live={{ acc: testAcc, layers: hidden.length }}
        liveBadge={`${hidden.length} kitten layer${hidden.length === 1 ? '' : 's'} · Test score ${(testAcc * 100).toFixed(0)}%`}
      />

      <div className="nn-toolbar">
        <div className="nn-toolbar-actions">
          <button type="button" className="btn btn-primary" id="nn-play" onClick={() => setPlaying((p) => !p)}>
            {playing ? <PauseIcon /> : <PlayIcon />} {playing ? 'Pause' : 'Train'}
          </button>
          <button type="button" className="btn btn-icon" id="nn-step" title="Step 1 epoch" onClick={stepOneEpoch} disabled={playing}>
            <StepIcon />
          </button>
          <button type="button" className="btn btn-icon" id="nn-reset" title="Reset weights" onClick={() => resetNetwork()}>
            <ResetIcon />
          </button>
        </div>

        <div className="nn-epoch">
          <div className="label">Epoch</div>
          <div className="value">{String(epoch).padStart(3, '0')}</div>
        </div>

        <div className="nn-toolbar-field">
          <label htmlFor="nn-lr">Learning rate</label>
          <select id="nn-lr" className="select" value={lr} onChange={(e) => setLr(Number(e.target.value))}>
            {[0.001, 0.003, 0.01, 0.03, 0.1, 0.3].map((v) => (
              <option key={v} value={v}>{v}</option>
            ))}
          </select>
        </div>

        <div className="nn-toolbar-field">
          <label htmlFor="nn-activation">Activation</label>
          <select id="nn-activation" className="select" value={activation} onChange={(e) => setActivation(e.target.value as Activation)}>
            <option value="tanh">Tanh</option>
            <option value="relu">ReLU</option>
            <option value="leakyrelu">LeakyReLU</option>
            <option value="sigmoid">Sigmoid</option>
            <option value="linear">Linear</option>
          </select>
        </div>

        <div className="nn-toolbar-field">
          <label htmlFor="nn-optimizer">Optimizer</label>
          <select id="nn-optimizer" className="select" value={optimizer} onChange={(e) => setOptimizer(e.target.value as OptimizerKind)}>
            <option value="adam">Adam</option>
            <option value="momentum">Momentum</option>
            <option value="sgd">SGD</option>
          </select>
        </div>

        <div className="nn-toolbar-field">
          <label htmlFor="nn-reg">Regularization</label>
          <select id="nn-reg" className="select" value={regKind} onChange={(e) => setRegKind(e.target.value as RegKind)}>
            <option value="none">None</option>
            <option value="l2">L2 (weight decay)</option>
            <option value="l1">L1 (sparse)</option>
          </select>
        </div>

        {regKind !== 'none' && (
          <div className="nn-toolbar-field">
            <label htmlFor="nn-regrate">Reg. rate</label>
            <select id="nn-regrate" className="select" value={regRate} onChange={(e) => setRegRate(Number(e.target.value))}>
              {[0.0005, 0.001, 0.003, 0.01, 0.03].map((v) => (
                <option key={v} value={v}>{v}</option>
              ))}
            </select>
          </div>
        )}

        <div className="nn-toolbar-field">
          <label htmlFor="nn-batch">Batch size</label>
          <select id="nn-batch" className="select" value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))}>
            {[10, 20, 32, 64].map((v) => (
              <option key={v} value={v}>{v}</option>
            ))}
          </select>
        </div>
      </div>

      <div className="nn-presets">
        <span className="muted" style={{ fontSize: '0.72rem', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.08em', marginRight: 4 }}>Presets:</span>
        {[
          { id: 'spiral', label: 'Spiral [6,4] tanh', run: () => { setDataset('spiral'); setActiveFeatIds(['x1', 'x2']); setHidden([6, 4]); setActivation('tanh'); setLr(0.03); setOptimizer('adam') } },
          { id: 'xor', label: 'XOR minimal [3]', run: () => { setDataset('xor'); setActiveFeatIds(['x1', 'x2']); setHidden([3]); setActivation('tanh'); setLr(0.03); setOptimizer('adam') } },
          { id: 'circles', label: 'Circles + x², y²', run: () => { setDataset('circles'); setActiveFeatIds(['x1', 'x2', 'x1sq', 'x2sq']); setHidden([2]); setActivation('tanh'); setLr(0.1); setOptimizer('adam') } },
          { id: 'linear-fail', label: 'Linear failure', run: () => { setDataset('spiral'); setActiveFeatIds(['x1', 'x2']); setHidden([4, 4]); setActivation('linear'); setLr(0.03); setOptimizer('adam') } },
          { id: 'multi', label: '3-class blobs', run: () => { setDataset('gaussian3'); setActiveFeatIds(['x1', 'x2']); setHidden([6]); setActivation('relu'); setLr(0.03); setOptimizer('adam') } },
        ].map((pr) => (
          <button key={pr.id} type="button" id={`nn-preset-${pr.id}`} className="nn-preset-btn" onClick={pr.run}>
            {pr.label}
          </button>
        ))}
      </div>

      <div className="nn-workbench">
        {/* Left: Data & Features */}
        <Panel title="Data & Features">
          <div className="controls">
            <Select
              id="nn-dataset"
              label="Dataset"
              value={dataset}
              options={(Object.keys(DATASET_LABELS) as ClassificationDataset[]).map((d) => ({ value: d, label: DATASET_LABELS[d] }))}
              onChange={setDataset}
            />
            <Slider id="nn-noise" label="Noise" value={noise} min={0} max={0.65} step={0.04} onChange={setNoise} format={(v) => v.toFixed(2)} />
            <Slider id="nn-split" label="Train ratio" value={splitPct} min={50} max={90} step={5} onChange={setSplitPct} format={(v) => `${v}%`} />
            <button type="button" className="btn btn-sm" id="nn-shuffle" onClick={() => setSeed(randomSeed())}>
              <ShuffleIcon /> Regenerate data
            </button>
            <hr className="divider" />
            <div className="field-label">
              <span>Input features</span>
              <span className="field-value">{activeFeats.length} on</span>
            </div>
            <div className="nn-feature-list">
              {FEATURES.map((def) => {
                const on = activeFeatIds.includes(def.id)
                return (
                  <button
                    key={def.id}
                    type="button"
                    id={`nn-feat-${def.id}`}
                    className={`nn-feature-btn ${on ? 'on' : ''}`}
                    onClick={() => toggleFeature(def.id)}
                  >
                    <FeatureThumb def={def} />
                    <span>{def.label}</span>
                    {on && <span className="feat-tag">ON</span>}
                  </button>
                )
              })}
            </div>
          </div>
        </Panel>

        {/* Center: Network graph */}
        <Panel
          title={`Network — ${hidden.length} hidden layer${hidden.length === 1 ? '' : 's'}`}
          actions={
            <>
              <button
                type="button"
                className="btn btn-sm"
                id="nn-add-layer"
                disabled={hidden.length >= 5}
                onClick={() => setHidden((h) => [...h, 4])}
              >
                <PlusIcon size={13} /> Layer
              </button>
              <button
                type="button"
                className="btn btn-sm"
                id="nn-rem-layer"
                disabled={hidden.length === 0}
                onClick={() => setHidden((h) => h.slice(0, -1))}
              >
                <MinusIcon size={13} /> Layer
              </button>
            </>
          }
        >
          <div className="nn-net-canvas" ref={netCanvasRef}>
            <svg className="nn-edges-svg">
              {edges.map((e, idx) => {
                const mx = (e.x1 + e.x2) / 2
                const mag = Math.abs(e.w)
                const active =
                  hoveredNode &&
                  ((hoveredNode.l === e.l && hoveredNode.i === e.from) ||
                    (hoveredNode.l === e.l + 1 && hoveredNode.i === e.to))
                const dim = hoveredNode && !active
                return (
                  <path
                    key={idx}
                    d={`M ${e.x1} ${e.y1} C ${mx} ${e.y1}, ${mx} ${e.y2}, ${e.x2} ${e.y2}`}
                    fill="none"
                    stroke={e.w >= 0 ? CLASS_HEX[1] : CLASS_HEX[0]}
                    strokeWidth={Math.max(0.7, Math.min(4.2, mag * 1.35 + (active ? 0.9 : 0)))}
                    opacity={dim ? 0.08 : Math.max(0.18, Math.min(0.88, mag * 0.45 + 0.14))}
                  />
                )
              })}
            </svg>

            {sizes.map((width, l) => {
              const isInput = l === 0
              const isOutput = l === sizes.length - 1
              return (
                <div key={l} className="nn-col">
                  <div className="nn-col-head">
                    <span className="nn-col-title">
                      {isInput ? 'Input' : isOutput ? 'Output' : `H${l} (${width})`}
                    </span>
                    {!isInput && !isOutput && (
                      <div className="nn-col-btns">
                        <button type="button" className="nn-mini-btn" id={`nn-h${l}-add`} disabled={width >= 8} onClick={() => updateLayerSize(l - 1, 1)}>+</button>
                        <button type="button" className="nn-mini-btn" id={`nn-h${l}-rem`} disabled={width <= 1} onClick={() => updateLayerSize(l - 1, -1)}>−</button>
                      </div>
                    )}
                  </div>
                  <div className="nn-nodes">
                    {Array.from({ length: width }, (_, i) => {
                      const key = `${l}-${i}`
                      const isAct = hoveredNode?.l === l && hoveredNode?.i === i
                      return (
                        <div key={key} style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
                          <div
                            className={`nn-node ${isAct ? 'active' : ''}`}
                            onMouseEnter={() => setHoveredNode({ l, i })}
                            onMouseLeave={() => setHoveredNode(null)}
                          >
                            <canvas
                              ref={(el) => {
                                if (el) nodeRefs.current.set(key, el)
                                else nodeRefs.current.delete(key)
                              }}
                              width={GRID_NODE}
                              height={GRID_NODE}
                            />
                          </div>
                          {isInput && <span className="nn-node-tag">{activeFeats[i]?.label}</span>}
                          {isOutput && <span className="nn-node-tag">{isMulti ? `Class ${'ABC'[i]}` : 'P(B)'}</span>}
                        </div>
                      )
                    })}
                  </div>
                </div>
              )
            })}
          </div>
          <div className="nn-hover-readout">
            {hoverInfo ? (
              <>
                <strong>{hoverInfo.title}</strong>
                {hoverInfo.bias !== null && <span className="mono muted">bias = {hoverInfo.bias.toFixed(3)}</span>}
              </>
            ) : (
              <span className="muted">Hover a neuron to highlight its weights. Blue lines are positive weights; orange lines are negative.</span>
            )}
          </div>
        </Panel>

        {/* Right: Output decision boundary + metrics */}
        <Panel title="Output">
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <Plot2D
              id="nn-output-plot"
              points={[...train, ...test]}
              background={background}
              backgroundResolution={GRID_OUT}
              pointStyle={(_p, i) => (i >= train.length ? { hollow: true, radius: 4 } : { radius: 4 })}
              onPointerMove={(w) => setProbePt(w)}
              drawOver={(ctx, v) => {
                if (!probePt) return
                const px = v.px(probePt.x)
                const py = v.py(probePt.y)
                ctx.save()
                ctx.strokeStyle = 'rgba(29,40,54,0.4)'
                ctx.setLineDash([3, 3])
                ctx.beginPath()
                ctx.moveTo(px, 0); ctx.lineTo(px, v.size)
                ctx.moveTo(0, py); ctx.lineTo(v.size, py)
                ctx.stroke()
                ctx.restore()
              }}
              hint="Hover to trace a point live"
            />
            {probePt && (() => {
              const featVec = activeFeats.map((f) => f.fn(probePt.x, probePt.y))
              const out = mlpRef.current.predict(featVec)
              const predTxt = isMulti
                ? `A ${(out[0] * 100).toFixed(0)}% · B ${(out[1] * 100).toFixed(0)}% · C ${(out[2] * 100).toFixed(0)}%`
                : `P(blue) = ${(out[0] * 100).toFixed(1)}%`
              return (
                <div className="muted mono" style={{ fontSize: '0.74rem', padding: '5px 8px', background: 'var(--paper)', border: '1px solid var(--line)', borderRadius: 'var(--r-sm)' }}>
                  ({probePt.x.toFixed(1)}, {probePt.y.toFixed(1)}) → {predTxt}
                </div>
              )
            })()}
            <Legend
              items={[
                { color: CLASS_HEX[0], label: 'Class A' },
                { color: CLASS_HEX[1], label: 'Class B' },
                ...(isMulti ? [{ color: CLASS_HEX[2], label: 'Class C' }] : []),
                { color: '#7f8993', label: 'Test (hollow)', hollow: true },
              ]}
            />
            <div className="stats">
              <Stat label="Train acc." value={`${(trainAcc * 100).toFixed(1)}%`} />
              <Stat label="Test acc." value={`${(testAcc * 100).toFixed(1)}%`} />
              <Stat label="Params" value={mlpRef.current.numParams} />
            </div>
            <div>
              <div className="field-label" style={{ marginBottom: 6 }}>
                <span>Loss curve</span>
                <span className="field-value mono">{trainLoss.toFixed(3)} / {testLoss.toFixed(3)}</span>
              </div>
              <MiniChart
                series={[
                  { label: 'Train loss', color: CLASS_HEX[1], values: lossHist.train },
                  { label: 'Test loss', color: CLASS_HEX[0], values: lossHist.test },
                ]}
                height={112}
                yMin={0}
              />
            </div>
          </div>
        </Panel>
      </div>

      <div className="theory">
        <Panel title="How it works (in plain English)">
          <p>
            Picture each neuron as a tiny kitten helper. It takes numbers from the layer before, multiplies each by a trust
            weight (blue = plus, orange = minus), adds a shift (bias), and bends the result through a dimmer switch like{' '}
            <code>tanh</code> or <code>ReLU</code>. Stacking layers lets later kittens mix straight lines into loops and spirals!
          </p>
          <p>
            Every round, clues run <strong>forward</strong> to make a guess, then orange error sparks run{' '}
            <strong>backward</strong> (backpropagation!) so every wire gently nudges itself downhill.
          </p>
          <Callout>
            <span>
              <strong>Try it:</strong> press <code>Train</code> on the default <em>Spiral</em> with <code>[6, 4]</code> and{' '}
              <code>tanh</code>. Then click <em>Linear failure</em> — without a curvy dimmer switch, even a deep stack of
              kittens can only draw one straight line!
            </span>
          </Callout>
        </Panel>
        <Panel title="Formula Decoder (Story → Math)">
          <InteractiveFormula
            title="What one layer of kittens computes"
            tokens={[
              { id: 'a', story: 'Next layer out', tex: '\\mathbf{a}^{(l)}', label: 'Signals sent to the next row of kittens', mlTerm: 'Layer activations a⁽ˡ⁾', meaning: `Flows through architecture ${sizes.join(' → ')}.`, value: activation, tone: 'c' },
              { id: 'eq', story: '=', tex: '=', interactive: false },
              { id: 'sig', story: 'Dimmer(', tex: '\\sigma(', label: 'Bends straight lines into curves', mlTerm: 'Activation function σ', meaning: 'Without this bend, even 100 layers collapse to 1 straight fence!', value: activation, tone: 'a' },
              { id: 'w', story: 'weights', tex: 'W^{(l)}', label: 'Trust knobs between layers', mlTerm: 'Weight matrix W⁽ˡ⁾', meaning: `Updated every mini-batch (${batchSize} dots) by ${optimizer} at step size ${lr}.`, value: `${mlpRef.current.numParams} knobs`, tone: 'b' },
              { id: 'prev', story: '× prev layer', tex: '\\mathbf{a}^{(l-1)}', label: 'Messages from the layer before', mlTerm: 'Previous activations', meaning: `${activeFeats.length} active starting clues enter layer 1.`, tone: 'ink' },
              { id: 'b', story: '+ shift)', tex: '+ \\mathbf{b}^{(l)})', label: 'Baseline nudge for every kitten', mlTerm: 'Bias vector b⁽ˡ⁾', meaning: 'Slides each neuron’s cut-off left or right.', tone: 'd' },
            ]}
            substitutedTex={`\\text{Arch: } [${sizes.join(',\\,')}] \\quad \\text{Loss: } ${trainLoss.toFixed(3)} \\quad \\text{Test acc: } ${(testAcc * 100).toFixed(1)}\\%`}
          />
          <Formula tex={'\\delta^{(l)} = \\big((W^{(l+1)})^\\top \\delta^{(l+1)}\\big) \\odot \\sigma\'(\\mathbf{z}^{(l)})'} caption="Blame travels backward through the weights × dimmer slope!" />
          <p className="muted" style={{ fontSize: '0.82rem' }}>
            Wire tweak: <M>{'\\nabla_{W^{(l)}} L = \\delta^{(l)} (\\mathbf{a}^{(l-1)})^\\top'}</M>.
          </p>
        </Panel>
      </div>

      <StoryCheck
        path="/playground/neural-network"
        experimentTitle="Compare Linear vs. Tanh on the Spiral!"
        experimentPrompt="Try the Linear failure preset and watch it get stuck with a straight fence — then press Spiral [6,4] tanh and watch every tiny kitten heatmap bend together!"
        liveReaction={`Team size: ${mlpRef.current.numParams} learnable knobs across [${sizes.join(' → ')}] · Test score: ${(testAcc * 100).toFixed(1)}% (epoch ${epoch}).`}
      />
      <LessonNav currentPath="/playground/neural-network" />
    </article>
  )
}
