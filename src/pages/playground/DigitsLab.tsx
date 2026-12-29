import { useCallback, useEffect, useRef, useState } from 'react'
import { Formula } from '../../components/Formula'
import { InteractiveFormula } from '../../components/InteractiveFormula'
import { CatStoryPlayer } from '../../components/CatStoryPlayer'
import { LessonNav, StoryCheck } from '../../components/StoryCheck'
import { MiniChart } from '../../components/MiniChart'
import { Callout, Panel, Select, Stat } from '../../components/ui'
import { EraserIcon, PauseIcon, PlayIcon, ResetIcon, ShuffleIcon } from '../../components/icons'
import { CLASS_HEX, divergingColor } from '../../lib/colors'
import { MLP, shuffledIndices, type Activation } from '../../lib/nn/mlp'
import {
  MNIST_PIXELS,
  loadMnist,
  loadPretrainedWeights,
  paintDigit,
  preprocessDrawnCanvas,
  type MnistData,
} from '../../lib/nn/mnist'
import { randomSeed } from '../../lib/rng'
import './DigitsLab.css'

type ArchId = 'h64' | 'h128' | 'deep'

const ARCHS: Record<ArchId, { label: string; sizes: number[] }> = {
  h64: { label: '[64] fast · 51k params', sizes: [784, 64, 10] },
  h128: { label: '[128] wide · 102k params', sizes: [784, 128, 10] },
  deep: { label: '[64, 32] deep · 53k params', sizes: [784, 64, 32, 10] },
}

function evalModel(mlp: MLP, X: Float32Array, Y: Uint8Array, n: number): { acc: number; loss: number } {
  const A = mlp.forwardBatch(X, n)
  const out = A[A.length - 1]
  let ok = 0
  let loss = 0
  for (let i = 0; i < n; i++) {
    let best = 0
    for (let c = 1; c < 10; c++) {
      if (out[i * 10 + c] > out[i * 10 + best]) best = c
    }
    if (best === Y[i]) ok++
    loss += -Math.log(Math.max(1e-7, out[i * 10 + Y[i]]))
  }
  return { acc: ok / n, loss: loss / n }
}

export default function DigitsLab() {
  const [mnist, setMnist] = useState<MnistData | null>(null)
  const [loadErr, setLoadErr] = useState<string | null>(null)
  const [statusLabel, setStatusLabel] = useState('Loading MNIST…')
  const [archId, setArchId] = useState<ArchId>('h64')
  const [activation, setActivation] = useState<Activation>('relu')
  const [lr, setLr] = useState(0.0025)
  const [training, setTraining] = useState(false)
  const [epoch, setEpoch] = useState(0)
  const [testAcc, setTestAcc] = useState<number | null>(null)
  const [trainLoss, setTrainLoss] = useState<number | null>(null)
  const [numParams, setNumParams] = useState(50890)
  const [accHist, setAccHist] = useState<number[]>([])
  const [lossHist, setLossHist] = useState<number[]>([])
  const [probs, setProbs] = useState<number[]>(() => new Array(10).fill(0))
  const [hasInput, setHasInput] = useState(false)
  const [hasDrawn, setHasDrawn] = useState(false)
  const [sampleIndices, setSampleIndices] = useState<number[]>(() => Array.from({ length: 16 }, (_, i) => i))
  const [weightTick, setWeightTick] = useState(0)

  const mlpRef = useRef<MLP>(new MLP({ sizes: [784, 64, 10], activation: 'relu', output: 'softmax', seed: 42 }))
  const padRef = useRef<HTMLCanvasElement>(null)
  const miniRef = useRef<HTMLCanvasElement>(null)
  const drawingRef = useRef(false)
  const lastPosRef = useRef<{ x: number; y: number } | null>(null)
  const inputVecRef = useRef<Float32Array>(new Float32Array(MNIST_PIXELS))
  const sampleCanvasRefs = useRef<(HTMLCanvasElement | null)[]>([])
  const weightCanvasRefs = useRef<(HTMLCanvasElement | null)[]>([])
  const trainOrderRef = useRef<Uint32Array | null>(null)
  const batchPtrRef = useRef(0)
  const epochLossRef = useRef({ sum: 0, count: 0 })

  const predictVector = useCallback((vec: Float32Array) => {
    inputVecRef.current = vec
    const out = mlpRef.current.predict(vec)
    setProbs(Array.from(out))
    setHasInput(vec.some((v) => v > 0.05))
    if (miniRef.current) paintDigit(miniRef.current, vec)
  }, [])

  const clearPad = useCallback(() => {
    const c = padRef.current
    if (c) {
      const ctx = c.getContext('2d')!
      ctx.fillStyle = '#000000'
      ctx.fillRect(0, 0, c.width, c.height)
    }
    inputVecRef.current = new Float32Array(MNIST_PIXELS)
    if (miniRef.current) paintDigit(miniRef.current, inputVecRef.current)
    setProbs(new Array(10).fill(0))
    setHasInput(false)
  }, [])

  // Paint first-layer weights as 28×28 diverging heatmaps
  useEffect(() => {
    const W0 = mlpRef.current.W[0]
    for (let h = 0; h < 16; h++) {
      const c = weightCanvasRefs.current[h]
      if (!c) continue
      const ctx = c.getContext('2d')!
      const img = ctx.createImageData(28, 28)
      const off = h * 784
      let mx = 1e-4
      for (let i = 0; i < 784; i++) mx = Math.max(mx, Math.abs(W0[off + i]))
      for (let i = 0; i < 784; i++) {
        const rgb = divergingColor(W0[off + i] / mx, 0.92)
        img.data[i * 4] = rgb[0]
        img.data[i * 4 + 1] = rgb[1]
        img.data[i * 4 + 2] = rgb[2]
        img.data[i * 4 + 3] = 255
      }
      ctx.putImageData(img, 0, 0)
    }
  }, [weightTick])

  // Paint sample thumbnails
  useEffect(() => {
    if (!mnist) return
    sampleIndices.forEach((idx, slot) => {
      const c = sampleCanvasRefs.current[slot]
      if (c) paintDigit(c, mnist.testX, idx * MNIST_PIXELS)
    })
  }, [mnist, sampleIndices, weightTick])

  // Load MNIST + pretrained weights on mount
  useEffect(() => {
    let alive = true
    ;(async () => {
      try {
        const [data, pre] = await Promise.all([loadMnist(), loadPretrainedWeights()])
        if (!alive) return
        const mlp = new MLP({ sizes: pre.sizes, activation: 'relu', output: 'softmax', seed: 42 })
        mlp.setWeights(pre.W, pre.b)
        mlpRef.current = mlp
        const ev = evalModel(mlp, data.testX, data.testY, data.nTest)
        setMnist(data)
        setNumParams(mlp.numParams)
        setTestAcc(ev.acc)
        setTrainLoss(ev.loss)
        setStatusLabel('Pre-trained [64] loaded')
        setWeightTick((t) => t + 1)
        // Show one real digit on startup so users see a live prediction immediately
        const vec = data.testX.slice(0, MNIST_PIXELS)
        predictVector(vec)
      } catch (e) {
        if (alive) setLoadErr(e instanceof Error ? e.message : String(e))
      }
    })()
    clearPad()
    return () => { alive = false }
  }, [clearPad, predictVector])

  const loadPretrained = useCallback(async () => {
    if (!mnist) return
    setTraining(false)
    const pre = await loadPretrainedWeights()
    setArchId('h64')
    setActivation('relu')
    const mlp = new MLP({ sizes: pre.sizes, activation: 'relu', output: 'softmax', seed: 42 })
    mlp.setWeights(pre.W, pre.b)
    mlpRef.current = mlp
    const ev = evalModel(mlp, mnist.testX, mnist.testY, mnist.nTest)
    setEpoch(0)
    setNumParams(mlp.numParams)
    setTestAcc(ev.acc)
    setTrainLoss(ev.loss)
    setAccHist([])
    setLossHist([])
    setStatusLabel('Pre-trained [64] loaded')
    setWeightTick((t) => t + 1)
    if (hasInput) predictVector(inputVecRef.current)
  }, [mnist, hasInput, predictVector])

  const resetScratch = useCallback((nextArch = archId, nextAct = activation) => {
    setTraining(false)
    const mlp = new MLP({ sizes: ARCHS[nextArch].sizes, activation: nextAct, output: 'softmax', seed: randomSeed() })
    mlpRef.current = mlp
    trainOrderRef.current = null
    batchPtrRef.current = 0
    epochLossRef.current = { sum: 0, count: 0 }
    setEpoch(0)
    setNumParams(mlp.numParams)
    setAccHist([])
    setLossHist([])
    setStatusLabel('Random weights (ready to train)')
    if (mnist) {
      const ev = evalModel(mlp, mnist.testX, mnist.testY, mnist.nTest)
      setTestAcc(ev.acc)
      setTrainLoss(ev.loss)
    }
    setWeightTick((t) => t + 1)
    if (hasInput) predictVector(inputVecRef.current)
  }, [archId, activation, mnist, hasInput, predictVector])

  // Live training loop (runs 2 mini-batches per frame)
  useEffect(() => {
    if (!training || !mnist) return
    let raf = 0
    const bs = 64
    const bx = new Float32Array(bs * MNIST_PIXELS)
    const by = new Uint8Array(bs)
    let localEpoch = epoch

    const step = () => {
      const mlp = mlpRef.current
      if (!trainOrderRef.current) {
        trainOrderRef.current = shuffledIndices(mnist.nTrain)
        batchPtrRef.current = 0
        epochLossRef.current = { sum: 0, count: 0 }
      }
      const order = trainOrderRef.current
      for (let b = 0; b < 2; b++) {
        const start = batchPtrRef.current
        const m = Math.min(bs, mnist.nTrain - start)
        for (let s = 0; s < m; s++) {
          const src = order[start + s]
          bx.set(mnist.trainX.subarray(src * MNIST_PIXELS, (src + 1) * MNIST_PIXELS), s * MNIST_PIXELS)
          by[s] = mnist.trainY[src]
        }
        const loss = mlp.trainBatch(bx, by, m, { lr, optimizer: 'adam', l2: 0.0001 })
        epochLossRef.current.sum += loss
        epochLossRef.current.count += 1
        batchPtrRef.current += m

        if (batchPtrRef.current >= mnist.nTrain) {
          localEpoch += 1
          const epLoss = epochLossRef.current.sum / Math.max(1, epochLossRef.current.count)
          const ev = evalModel(mlp, mnist.testX, mnist.testY, mnist.nTest)
          setEpoch(localEpoch)
          setTrainLoss(epLoss)
          setTestAcc(ev.acc)
          setAccHist((h) => [...h, ev.acc * 100])
          setLossHist((h) => [...h, epLoss])
          setStatusLabel(`Training live · epoch ${localEpoch}`)
          setWeightTick((t) => t + 1)
          if (hasInput) predictVector(inputVecRef.current)
          trainOrderRef.current = shuffledIndices(mnist.nTrain)
          batchPtrRef.current = 0
          epochLossRef.current = { sum: 0, count: 0 }
          break
        }
      }
      raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [training, mnist, lr]) // eslint-disable-line react-hooks/exhaustive-deps

  // Pointer drawing handlers
  const getPadCoords = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const c = padRef.current!
    const rect = c.getBoundingClientRect()
    return {
      x: ((e.clientX - rect.left) / rect.width) * c.width,
      y: ((e.clientY - rect.top) / rect.height) * c.height,
    }
  }

  const drawStroke = (x1: number, y1: number, x2: number, y2: number) => {
    const c = padRef.current!
    const ctx = c.getContext('2d')!
    ctx.strokeStyle = '#ffffff'
    ctx.lineWidth = 18
    ctx.lineCap = 'round'
    ctx.lineJoin = 'round'
    ctx.beginPath()
    ctx.moveTo(x1, y1)
    ctx.lineTo(x2, y2)
    ctx.stroke()
    setHasDrawn(true)
    predictVector(preprocessDrawnCanvas(c))
  }

  const trySampleDigit = (testIdx: number) => {
    if (!mnist) return
    const vec = mnist.testX.slice(testIdx * MNIST_PIXELS, (testIdx + 1) * MNIST_PIXELS)
    // Also render into pad for visual feedback
    const c = padRef.current
    if (c) {
      const tmp = document.createElement('canvas')
      paintDigit(tmp, vec)
      const ctx = c.getContext('2d')!
      ctx.fillStyle = '#000'
      ctx.fillRect(0, 0, c.width, c.height)
      ctx.imageSmoothingEnabled = false
      ctx.drawImage(tmp, 0, 0, c.width, c.height)
    }
    predictVector(vec)
  }

  const shuffleSamples = () => {
    if (!mnist) return
    const picks: number[] = []
    while (picks.length < 16) {
      const r = Math.floor(Math.random() * mnist.nTest)
      if (!picks.includes(r)) picks.push(r)
    }
    setSampleIndices(picks)
  }

  const topDigit = probs.reduce((best, p, i) => (p > probs[best] ? i : best), 0)
  const samplePreds = mnist
    ? sampleIndices.map((idx) => {
        const out = mlpRef.current.predict(mnist.testX.subarray(idx * MNIST_PIXELS, (idx + 1) * MNIST_PIXELS))
        let best = 0
        for (let c = 1; c < 10; c++) if (out[c] > out[best]) best = c
        return { idx, truth: mnist.testY[idx], pred: best }
      })
    : []

  return (
    <article className="page">
      <header className="page-head">
        <div className="eyebrow">Playground · Vision</div>
        <h1>MNIST Digit Recognizer</h1>
        <p className="lede">
          Draw any number from 0 to 9 and watch Mochi’s brain read it right inside your browser! Her 784 pixel eyes wake up
          pattern-spotting neurons and vote on the winner.
        </p>
      </header>

      <CatStoryPlayer
        topic="digits"
        live={{ digit: hasInput ? topDigit : '7' }}
        liveBadge={hasInput ? `Mochi thinks you drew: ${topDigit} (${(probs[topDigit] * 100).toFixed(0)}%)` : 'Draw 0–9 below!'}
      />

      {loadErr && (
        <Callout>
          <span><strong>Error loading MNIST data:</strong> {loadErr}</span>
        </Callout>
      )}

      <div className="digits-grid">
        {/* Left: Draw a digit */}
        <Panel
          title="Draw a digit"
          actions={<span className="badge">{statusLabel}</span>}
        >
          <div className="digits-pad-row">
            <div className="digits-pad-wrap">
              <canvas
                id="digits-pad"
                ref={padRef}
                width={224}
                height={224}
                className="digits-pad"
                onPointerDown={(e) => {
                  e.currentTarget.setPointerCapture(e.pointerId)
                  drawingRef.current = true
                  const pos = getPadCoords(e)
                  lastPosRef.current = pos
                  drawStroke(pos.x, pos.y, pos.x + 0.1, pos.y + 0.1)
                }}
                onPointerMove={(e) => {
                  if (!drawingRef.current || !lastPosRef.current) return
                  const pos = getPadCoords(e)
                  drawStroke(lastPosRef.current.x, lastPosRef.current.y, pos.x, pos.y)
                  lastPosRef.current = pos
                }}
                onPointerUp={() => {
                  drawingRef.current = false
                  lastPosRef.current = null
                }}
              />
              <div className="control-row">
                <button type="button" className="btn btn-sm" id="digits-clear" onClick={clearPad}>
                  <EraserIcon size={14} /> Clear pad
                </button>
                <button
                  type="button"
                  className="btn btn-sm btn-ghost"
                  id="digits-random-digit"
                  disabled={!mnist}
                  onClick={() => mnist && trySampleDigit(Math.floor(Math.random() * mnist.nTest))}
                >
                  <ShuffleIcon size={14} /> Random test digit
                </button>
              </div>
            </div>

            <div className="digits-preview-col">
              <div className="digits-mini-wrap">
                <canvas ref={miniRef} width={28} height={28} className="digits-mini-canvas" aria-label="28 by 28 normalized input" />
                <div className="digits-prediction-hero">
                  <span className="stat-label">Prediction</span>
                  <span className="digit" id="digits-prediction">{hasInput ? topDigit : '—'}</span>
                  <span className="muted mono" style={{ fontSize: '0.78rem' }}>
                    {hasInput ? `${(probs[topDigit] * 100).toFixed(1)}% conf.` : 'Draw 0–9'}
                  </span>
                </div>
              </div>
              <div className="digits-probs">
                {probs.map((p, d) => (
                  <div key={d} className={`digits-prob-row ${hasInput && d === topDigit ? 'top' : ''}`}>
                    <span className="mono">{d}</span>
                    <div className="digits-prob-track">
                      <div className="digits-prob-fill" style={{ width: `${hasInput ? (p * 100).toFixed(1) : 0}%` }} />
                    </div>
                    <span className="mono" style={{ textAlign: 'right' }}>{hasInput ? `${(p * 100).toFixed(0)}%` : '—'}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </Panel>

        {/* Right: Train in browser */}
        <Panel title="Train in browser (5,000 train / 1,000 test)">
          <div className="controls">
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
              <Select
                id="digits-arch"
                label="Architecture"
                value={archId}
                options={(Object.keys(ARCHS) as ArchId[]).map((k) => ({ value: k, label: ARCHS[k].label }))}
                onChange={(id) => { setArchId(id); resetScratch(id, activation) }}
              />
              <Select
                id="digits-act"
                label="Activation"
                value={activation}
                options={[
                  { value: 'relu', label: 'ReLU' },
                  { value: 'tanh', label: 'Tanh' },
                ]}
                onChange={(a) => { setActivation(a); resetScratch(archId, a) }}
              />
            </div>
            <Select
              id="digits-lr"
              label="Adam learning rate"
              value={lr}
              options={[0.001, 0.0025, 0.005, 0.01].map((v) => ({ value: v, label: String(v) }))}
              onChange={setLr}
            />
            <div className="control-row">
              <button type="button" className="btn btn-primary" id="digits-train" disabled={!mnist} onClick={() => setTraining((t) => !t)}>
                {training ? <PauseIcon /> : <PlayIcon />} {training ? 'Pause training' : epoch > 0 ? 'Continue training' : 'Train from here'}
              </button>
              <button type="button" className="btn" id="digits-reset" disabled={!mnist} onClick={() => resetScratch()}>
                <ResetIcon /> Random init
              </button>
              <button type="button" className="btn btn-ghost" id="digits-pretrained" disabled={!mnist} onClick={loadPretrained}>
                Load pre-trained
              </button>
            </div>
            <div className="stats">
              <Stat label="Epoch" value={epoch} />
              <Stat label="Test acc." value={testAcc !== null ? `${(testAcc * 100).toFixed(1)}%` : '—'} />
              <Stat label="Loss" value={trainLoss !== null ? trainLoss.toFixed(3) : '—'} />
              <Stat label="Params" value={`${(numParams / 1000).toFixed(1)}k`} />
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
              <MiniChart series={[{ label: 'Test acc %', color: CLASS_HEX[2], values: accHist }]} height={96} yMin={0} yMax={100} yFormat={(v) => `${v.toFixed(0)}%`} emptyText="Train to plot" />
              <MiniChart series={[{ label: 'Loss', color: CLASS_HEX[0], values: lossHist }]} height={96} yMin={0} emptyText="Train to plot" />
            </div>
          </div>
        </Panel>
      </div>

      <div className="digits-bottom-grid">
        <Panel
          title="Real MNIST test digits (click to inspect)"
          actions={
            <button type="button" className="btn btn-sm btn-ghost" id="digits-shuffle-samples" disabled={!mnist} onClick={shuffleSamples}>
              <ShuffleIcon size={13} /> Shuffle
            </button>
          }
        >
          <div className="digits-samples">
            {samplePreds.map((s, slot) => {
              const wrong = s.pred !== s.truth
              return (
                <button
                  key={`${s.idx}-${slot}`}
                  type="button"
                  className={`digits-sample-card ${wrong ? 'wrong' : ''}`}
                  onClick={() => trySampleDigit(s.idx)}
                  title={`True: ${s.truth}, Predicted: ${s.pred}`}
                >
                  <canvas ref={(el) => { sampleCanvasRefs.current[slot] = el }} width={28} height={28} />
                  <span className="digits-sample-tag">{s.pred}{wrong ? `≠${s.truth}` : ''}</span>
                </button>
              )
            })}
          </div>
        </Panel>

        <Panel title="First-layer neuron weights (16 of them)">
          <div className="digits-weights">
            {Array.from({ length: 16 }, (_, h) => (
              <canvas key={h} ref={(el) => { weightCanvasRefs.current[h] = el }} width={28} height={28} title={`Hidden neuron ${h + 1}`} />
            ))}
          </div>
          <p className="muted" style={{ fontSize: '0.82rem', marginTop: 10, marginBottom: 0 }}>
            Blue pixels excite the neuron; orange pixels inhibit it. After training, these 28×28 templates start to look like
            loops, edges, and diagonal strokes!
          </p>
        </Panel>
      </div>

      <div className="theory">
        <Panel title="How it works (in plain English)">
          <p>
            Every 28×28 black-and-white doodle turns into a line of <strong>784 brightness numbers</strong> (0 = dark, 1 = bright
            ink). The hidden kittens look for clues like top bars, curves, and loops, then pass votes to 10 output neurons — one
            for each digit 0 through 9!
          </p>
          <p>
            When you draw on the pad, Mochi neatly crops your number, shrinks it to fit <code>20×20</code>, and slides it to the
            exact middle of a <code>28×28</code> box (shown next to the big prediction), just like the real MNIST dataset.
          </p>
          <Callout>
            <span>
              <strong>Try it:</strong> hit <code>Random init</code>, then <code>Train from here</code>! Watch accuracy jump from
              ~10% (pure guessing) past 90% in seconds while those 16 noisy weight tiles sharpen into real stroke templates!
            </span>
          </Callout>
        </Panel>
        <Panel title="Formula Decoder (Story → Math)">
          <InteractiveFormula
            title="How 10 digit scores become fair % votes"
            tokens={[
              { id: 'pk', story: 'Winner % chance', tex: '\\hat{p}_k', label: `Mochi’s confidence in digit ${hasInput ? topDigit : '—'}`, mlTerm: 'Softmax probability p̂ₖ', meaning: 'All 10 bars add up to exactly 100%!', value: hasInput ? `${(probs[topDigit] * 100).toFixed(1)}%` : '—', tone: 'c' },
              { id: 'eq', story: '=', tex: '=', interactive: false },
              { id: 'num', story: 'boost(digit score)', tex: 'e^{z_k}', label: 'Makes every raw score positive & boosts winners', mlTerm: 'Exponentiated logit eᶻ', meaning: 'Even negative raw scores turn positive, and higher scores stand out sharply.', tone: 'b' },
              { id: 'div', story: '÷', tex: '/', interactive: false },
              { id: 'den', story: 'all 10 boosted scores', tex: '\\sum_{j=0}^{9} e^{z_j}', label: 'Sum across digits 0 to 9', mlTerm: 'Softmax normalizer', meaning: 'Dividing guarantees all 10 probabilities sum cleanly to 1.00 (100%)!', value: 'sum = 100%', tone: 'a' },
            ]}
            substitutedTex={hasInput ? `\\hat{p}_{${topDigit}} = ${(probs[topDigit] ?? 0).toFixed(3)}, \\qquad -\\log \\hat{p}_{${topDigit}} = ${(-Math.log(Math.max(1e-6, probs[topDigit] || 0))).toFixed(3)}` : undefined}
          />
          <Formula tex={'L = -\\log \\hat{p}_y'} caption="Oops! score: huge penalty if Mochi gives low % to the true digit." />
        </Panel>
      </div>

      <StoryCheck
        path="/playground/digits"
        experimentTitle="Draw a tricky digit or watch Mochi learn!"
        experimentPrompt="Draw a messy 3, 5, or 8 on the black pad and watch how her centered 28×28 view shifts. Then press Random init → Train from here to watch her brain learn live!"
        liveReaction={
          hasDrawn
            ? `Mochi reads your drawing as “${topDigit}” with ${(probs[topDigit] * 100).toFixed(0)}% confidence!`
            : epoch > 0
              ? `Live training epoch ${epoch} · Test accuracy: ${testAcc !== null ? (testAcc * 100).toFixed(1) : '—'}%!`
              : 'Draw a digit 0–9 or tap any real MNIST thumbnail above!'
        }
      />
      <LessonNav currentPath="/playground/digits" />
    </article>
  )
}
