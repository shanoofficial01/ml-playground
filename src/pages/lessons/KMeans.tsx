import { useCallback, useEffect, useMemo, useState } from 'react'
import { LessonLayout } from '../../components/LessonLayout'
import { Plot2D } from '../../components/Plot2D'
import { Formula } from '../../components/Formula'
import { InteractiveFormula } from '../../components/InteractiveFormula'
import { CatStoryPlayer } from '../../components/CatStoryPlayer'
import { LessonNav, StoryCheck } from '../../components/StoryCheck'
import { MiniBarChart, MiniChart } from '../../components/MiniChart'
import { Callout, Legend, Segmented, Slider, Stat, Toggle } from '../../components/ui'
import { PauseIcon, PlayIcon, ResetIcon, ShuffleIcon, StepIcon } from '../../components/icons'
import { CLASS_HEX, INK, classTint, type RGB } from '../../lib/colors'
import { makeClusters, type Point } from '../../lib/datasets'
import { makeRng, randomSeed } from '../../lib/rng'

type InitMethod = 'kmeans++' | 'random'
type Phase = 'assign' | 'update' | 'converged'

interface Centroid {
  x: number
  y: number
}

function initCentroids(points: Point[], k: number, method: InitMethod, seed: number): Centroid[] {
  if (!points.length) return []
  const rng = makeRng(seed + 101)
  const chosen: Centroid[] = []
  const first = points[Math.floor(rng() * points.length)]
  chosen.push({ x: first.x, y: first.y })

  while (chosen.length < Math.min(k, points.length)) {
    if (method === 'random') {
      const idx = Math.floor(rng() * points.length)
      chosen.push({ x: points[idx].x, y: points[idx].y })
    } else {
      const dists = points.map((p) => {
        let minD2 = Infinity
        for (const c of chosen) {
          const d2 = (p.x - c.x) ** 2 + (p.y - c.y) ** 2
          if (d2 < minD2) minD2 = d2
        }
        return minD2
      })
      const sum = dists.reduce((a, b) => a + b, 0)
      let r = rng() * sum
      let pick = points.length - 1
      for (let i = 0; i < dists.length; i++) {
        r -= dists[i]
        if (r <= 0) {
          pick = i
          break
        }
      }
      chosen.push({ x: points[pick].x, y: points[pick].y })
    }
  }
  return chosen
}

function assignPoints(points: Point[], centroids: Centroid[]): { assignments: number[]; inertia: number } {
  let inertia = 0
  const assignments = points.map((p) => {
    let best = 0
    let bestD2 = Infinity
    for (let c = 0; c < centroids.length; c++) {
      const d2 = (p.x - centroids[c].x) ** 2 + (p.y - centroids[c].y) ** 2
      if (d2 < bestD2) {
        bestD2 = d2
        best = c
      }
    }
    inertia += bestD2
    return best
  })
  return { assignments, inertia }
}

function computeInertiaForK(points: Point[], k: number): number {
  if (!points.length) return 0
  let centroids = initCentroids(points, k, 'kmeans++', 42 + k)
  let inertia = 0
  for (let it = 0; it < 20; it++) {
    const res = assignPoints(points, centroids)
    inertia = res.inertia
    const sums = Array.from({ length: k }, () => ({ x: 0, y: 0, n: 0 }))
    for (let i = 0; i < points.length; i++) {
      const s = sums[res.assignments[i]]
      s.x += points[i].x
      s.y += points[i].y
      s.n++
    }
    let moved = 0
    centroids = centroids.map((c, idx) => {
      const s = sums[idx]
      if (s.n === 0) return c
      const nx = s.x / s.n
      const ny = s.y / s.n
      moved += Math.hypot(nx - c.x, ny - c.y)
      return { x: nx, y: ny }
    })
    if (moved < 1e-4) break
  }
  return inertia
}

export default function KMeans() {
  const [trueK, setTrueK] = useState(4)
  const [k, setK] = useState(4)
  const [noise, setNoise] = useState(0.28)
  const [seed, setSeed] = useState(5)
  const [initMethod, setInitMethod] = useState<InitMethod>('kmeans++')
  const [showVoronoi, setShowVoronoi] = useState(true)
  const [playing, setPlaying] = useState(false)
  const [extra, setExtra] = useState<Point[]>([])

  const basePts = useMemo(() => makeClusters(trueK, { n: 210, noise, seed }), [trueK, noise, seed])
  const points = useMemo(() => [...basePts, ...extra], [basePts, extra])

  const [centroids, setCentroids] = useState<Centroid[]>(() => initCentroids(basePts, 4, 'kmeans++', 5))
  const [history, setHistory] = useState<Centroid[][]>(() => initCentroids(basePts, 4, 'kmeans++', 5).map((c) => [c]))
  const [assignments, setAssignments] = useState<number[]>(() => new Array(basePts.length).fill(-1))
  const [phase, setPhase] = useState<Phase>('assign')
  const [iter, setIter] = useState(0)
  const [inertiaHist, setInertiaHist] = useState<number[]>([])

  const resetAlgo = useCallback(
    (pts = points, nextK = k, method = initMethod, sd = seed) => {
      setPlaying(false)
      const c = initCentroids(pts, nextK, method, sd)
      setCentroids(c)
      setHistory(c.map((pt) => [pt]))
      setAssignments(new Array(pts.length).fill(-1))
      setPhase('assign')
      setIter(0)
      setInertiaHist([])
    },
    [points, k, initMethod, seed],
  )

  const stepPhase = useCallback(() => {
    if (phase === 'converged' || !points.length) {
      setPlaying(false)
      return
    }
    if (phase === 'assign') {
      const { assignments: nextA, inertia } = assignPoints(points, centroids)
      const unchanged = nextA.every((a, i) => a === assignments[i]) && assignments.length === nextA.length && assignments[0] !== -1
      setAssignments(nextA)
      setInertiaHist((h) => [...h, inertia])
      if (unchanged) {
        setPhase('converged')
        setPlaying(false)
      } else {
        setPhase('update')
      }
    } else {
      const sums = Array.from({ length: centroids.length }, () => ({ x: 0, y: 0, n: 0 }))
      for (let i = 0; i < points.length; i++) {
        const a = assignments[i]
        if (a < 0 || a >= sums.length) continue
        sums[a].x += points[i].x
        sums[a].y += points[i].y
        sums[a].n++
      }
      let moved = 0
      const nextC = centroids.map((c, idx) => {
        const s = sums[idx]
        if (s.n === 0) return c
        const nx = s.x / s.n
        const ny = s.y / s.n
        moved += Math.hypot(nx - c.x, ny - c.y)
        return { x: nx, y: ny }
      })
      setCentroids(nextC)
      setHistory((prev) => prev.map((trail, idx) => [...trail, nextC[idx]]))
      setIter((n) => n + 1)
      if (moved < 1e-4) {
        setPhase('converged')
        setPlaying(false)
      } else {
        setPhase('assign')
      }
    }
  }, [phase, points, centroids, assignments])

  useEffect(() => {
    if (!playing) return
    const timer = window.setInterval(stepPhase, 480)
    return () => window.clearInterval(timer)
  }, [playing, stepPhase])

  const displayPoints = useMemo(
    () => points.map((p, i) => ({ x: p.x, y: p.y, label: assignments[i] ?? -1 })),
    [points, assignments],
  )

  const background = useMemo(() => {
    if (!showVoronoi || !centroids.length) return null
    return (x: number, y: number): RGB => {
      let best = 0
      let bestD2 = Infinity
      for (let c = 0; c < centroids.length; c++) {
        const d2 = (x - centroids[c].x) ** 2 + (y - centroids[c].y) ** 2
        if (d2 < bestD2) {
          bestD2 = d2
          best = c
        }
      }
      return classTint(best, 0.24)
    }
  }, [showVoronoi, centroids])

  const elbowItems = useMemo(
    () =>
      [1, 2, 3, 4, 5, 6, 7, 8].map((kv) => ({
        label: String(kv),
        value: computeInertiaForK(points, kv),
        highlight: kv === k,
        color: kv === k ? CLASS_HEX[0] : '#a5b2ba',
        displayValue: '',
      })),
    [points, k],
  )

  const currentInertia = inertiaHist.length ? inertiaHist[inertiaHist.length - 1] : null

  return (
    <LessonLayout
      title="K-Means Clustering"
      lede="No labels at all! Mochi drops k cozy baskets on a messy rug, rolls each yarn ball into the nearest basket, and slides every basket to the middle of its toys."
      story={
        <CatStoryPlayer
          topic="kmeans"
          live={{ k, phase }}
          liveBadge={`${k} baskets · ${phase === 'converged' ? 'Settled!' : `Next: ${phase}`}`}
        />
      }
      visual={
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <Plot2D
            id="kmeans-plot"
            points={displayPoints}
            background={background}
            backgroundResolution={72}
            onPointerDown={(w) => {
              const next = [...extra, { x: w.x, y: w.y, label: -1 }]
              setExtra(next)
              setAssignments((a) => [...a, -1])
              if (phase === 'converged') setPhase('assign')
            }}
            drawOver={(ctx, v) => {
              // Movement trails
              for (let c = 0; c < history.length; c++) {
                const trail = history[c]
                if (trail.length < 2) continue
                ctx.save()
                ctx.strokeStyle = CLASS_HEX[c % CLASS_HEX.length]
                ctx.lineWidth = 2.2
                ctx.setLineDash([4, 4])
                ctx.beginPath()
                ctx.moveTo(v.px(trail[0].x), v.py(trail[0].y))
                for (let i = 1; i < trail.length; i++) ctx.lineTo(v.px(trail[i].x), v.py(trail[i].y))
                ctx.stroke()
                ctx.restore()
              }
              // Centroids
              for (let c = 0; c < centroids.length; c++) {
                const cx = v.px(centroids[c].x)
                const cy = v.py(centroids[c].y)
                ctx.save()
                ctx.beginPath()
                ctx.arc(cx, cy, 10, 0, Math.PI * 2)
                ctx.fillStyle = CLASS_HEX[c % CLASS_HEX.length]
                ctx.fill()
                ctx.lineWidth = 3
                ctx.strokeStyle = '#ffffff'
                ctx.stroke()
                ctx.lineWidth = 1.6
                ctx.strokeStyle = INK
                ctx.stroke()
                // Crosshair
                ctx.beginPath()
                ctx.moveTo(cx - 4, cy - 4)
                ctx.lineTo(cx + 4, cy + 4)
                ctx.moveTo(cx + 4, cy - 4)
                ctx.lineTo(cx - 4, cy + 4)
                ctx.strokeStyle = '#ffffff'
                ctx.lineWidth = 1.8
                ctx.stroke()
                ctx.restore()
              }
            }}
            hint="Click to add an unlabelled point · Step through Assign → Update"
          />
          <Legend
            items={[
              { color: '#7f8993', label: 'Unassigned points' },
              { color: CLASS_HEX[0], label: 'Centroids (large × markers)' },
              { color: CLASS_HEX[1], label: 'Movement trails (dashed)' },
            ]}
          />
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12 }}>
            <div>
              <div className="field-label" style={{ marginBottom: 6 }}>
                <span>Inertia (WCSS) by step</span>
                <span className="muted" style={{ fontSize: '0.75rem' }}>always drops</span>
              </div>
              <MiniChart
                series={[{ label: 'WCSS', color: CLASS_HEX[1], values: inertiaHist }]}
                height={112}
                yMin={0}
                yFormat={(v) => v.toFixed(0)}
                emptyText="Click Step: Assign to begin"
              />
            </div>
            <div>
              <div className="field-label" style={{ marginBottom: 6 }}>
                <span>Elbow curve (k = 1…8)</span>
                <span className="muted" style={{ fontSize: '0.75rem' }}>k = {k} highlighted</span>
              </div>
              <MiniBarChart items={elbowItems} height={112} yFormat={(v) => v.toFixed(0)} />
            </div>
          </div>
        </div>
      }
      controls={
        <>
          <Slider
            id="kmeans-k"
            label="k (clusters to find)"
            value={k}
            min={2}
            max={6}
            step={1}
            onChange={(nextK) => {
              setK(nextK)
              resetAlgo(points, nextK, initMethod, seed)
            }}
          />
          <Slider
            id="kmeans-true-k"
            label="True blobs in data"
            value={trueK}
            min={2}
            max={6}
            step={1}
            onChange={(tk) => {
              setTrueK(tk)
              setExtra([])
              const np = makeClusters(tk, { n: 210, noise, seed })
              resetAlgo(np, k, initMethod, seed)
            }}
          />
          <Slider
            id="kmeans-noise"
            label="Cluster spread"
            value={noise}
            min={0.05}
            max={0.75}
            step={0.05}
            onChange={(ns) => {
              setNoise(ns)
              setExtra([])
              const np = makeClusters(trueK, { n: 210, noise: ns, seed })
              resetAlgo(np, k, initMethod, seed)
            }}
            format={(v) => v.toFixed(2)}
          />
          <Segmented
            id="kmeans-init"
            label="Initialization"
            value={initMethod}
            options={[
              { value: 'kmeans++', label: 'K-Means++' },
              { value: 'random', label: 'Random' },
            ]}
            onChange={(m) => {
              setInitMethod(m)
              resetAlgo(points, k, m, seed)
            }}
          />
          <Toggle id="kmeans-voronoi" label="Shade Voronoi regions" checked={showVoronoi} onChange={setShowVoronoi} />
          <div className="control-row">
            <button type="button" className="btn btn-primary" id="kmeans-step" onClick={stepPhase} disabled={phase === 'converged' || playing}>
              <StepIcon /> {phase === 'assign' ? 'Step: Assign' : phase === 'update' ? 'Step: Update' : 'Converged'}
            </button>
            <button type="button" className="btn" id="kmeans-play" onClick={() => setPlaying((p) => !p)} disabled={phase === 'converged'}>
              {playing ? <PauseIcon /> : <PlayIcon />} {playing ? 'Pause' : 'Play'}
            </button>
          </div>
          <div className="control-row">
            <button type="button" className="btn btn-ghost" id="kmeans-reset" onClick={() => resetAlgo(points, k, initMethod, randomSeed())}>
              <ResetIcon /> Re-seed centroids
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              id="kmeans-shuffle"
              onClick={() => {
                const sd = randomSeed()
                setSeed(sd)
                setExtra([])
                const np = makeClusters(trueK, { n: 210, noise, seed: sd })
                resetAlgo(np, k, initMethod, sd)
              }}
            >
              <ShuffleIcon /> New data
            </button>
          </div>
          <hr className="divider" />
          <div className="stats">
            <Stat label="Iteration" value={iter} />
            <Stat label="Phase" value={phase === 'assign' ? 'Assign' : phase === 'update' ? 'Update' : 'Done'} />
            <Stat label="WCSS" value={currentInertia !== null ? currentInertia.toFixed(1) : '—'} />
          </div>
        </>
      }
      how={
        <>
          <p>
            K-Means repeats two simple steps until nothing moves:
          </p>
          <ol>
            <li><strong>Assign:</strong> color every point according to whichever centroid is closest (Voronoi regions).</li>
            <li><strong>Update:</strong> move each centroid to the average position of the points assigned to it.</li>
          </ol>
          <p>
            Because both steps can only lower the <strong>within-cluster sum of squares (WCSS)</strong>, the algorithm is
            guaranteed to converge — though a poor random start can trap it in a suboptimal local minimum.{' '}
            <strong>K-Means++</strong> spreads initial centroids apart to avoid that.
          </p>
          <Callout>
            <span>
              <strong>Try it:</strong> look at the <em>Elbow curve</em> bar chart when there are 4 true blobs. Notice how WCSS
              drops sharply from k=1 to k=4, then flattens out — that "elbow" is how practitioners guess the right k!
            </span>
          </Callout>
        </>
      }
      math={
        <>
          <InteractiveFormula
            title="How messy the living room still is"
            tokens={[
              { id: 'j', story: 'Room messiness', tex: 'J', label: 'Total squared gap to baskets', mlTerm: 'Inertia (WCSS)', meaning: 'Lower means every yarn ball sits snug and close to its basket!', value: currentInertia !== null ? currentInertia.toFixed(1) : 'click Assign', tone: 'a' },
              { id: 'eq', story: '=', tex: '=', interactive: false },
              { id: 'sumk', story: `All ${k} baskets`, tex: '\\sum_{c=1}^{k}', label: 'Every basket on the rug', mlTerm: 'Sum over k clusters', meaning: 'Adds up messiness across all k baskets.', value: `k = ${k}`, tone: 'c' },
              { id: 'sump', story: 'toys in basket', tex: '\\sum_{\\mathbf{x}_i \\in S_c}', label: 'Points assigned to basket c', mlTerm: 'Cluster members Sᶜ', meaning: 'Each toy belongs strictly to whichever basket is closest.', value: `turn ${iter}`, tone: 'b' },
              { id: 'd2', story: '(toy − basket)²', tex: '\\|\\mathbf{x}_i - \\boldsymbol{\\mu}_c\\|^2', label: 'Distance squared to center μc', mlTerm: 'Squared distance to centroid', meaning: 'Moving the basket to the exact average shrinks this sum every turn!', value: phase, tone: 'd' },
            ]}
            substitutedTex={currentInertia !== null ? `\\text{WCSS}(k=${k},\\, \\text{turn}=${iter}) = ${currentInertia.toFixed(1)}` : undefined}
          />
          <Formula tex={'\\boldsymbol{\\mu}_c \\leftarrow \\frac{1}{|S_c|} \\sum_{\\mathbf{x}_i \\in S_c} \\mathbf{x}_i'} caption="Move each basket to the exact average spot of its toys!" />
        </>
      }
      footer={
        <>
          <StoryCheck
            path="/learn/kmeans"
            experimentTitle="Spot the 'elbow' bend!"
            experimentPrompt="Compare the Elbow bar chart underneath the rug with True blobs = 4. Watch messiness plummet from k=1 to k=4, then barely budge afterward!"
            liveReaction={
              phase === 'converged'
                ? `Settled after ${iter} turns! Every basket sits snugly in the middle of its yarn balls.`
                : `Click Step: ${phase === 'assign' ? 'Assign (roll toys in)' : 'Update (slide baskets)'} to watch one move!`
            }
          />
          <LessonNav currentPath="/learn/kmeans" />
        </>
      }
    />
  )
}
