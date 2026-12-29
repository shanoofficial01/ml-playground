import { useMemo, useState } from 'react'
import { LessonLayout } from '../../components/LessonLayout'
import { Plot2D } from '../../components/Plot2D'
import { Formula } from '../../components/Formula'
import { InteractiveFormula } from '../../components/InteractiveFormula'
import { CatStoryPlayer } from '../../components/CatStoryPlayer'
import { LessonNav, StoryCheck } from '../../components/StoryCheck'
import { Callout, Legend, Segmented, Select, Slider, Stat, Toggle } from '../../components/ui'
import { ResetIcon, ShuffleIcon } from '../../components/icons'
import { CLASS_HEX, INK, classTint, mix, type RGB } from '../../lib/colors'
import { DATASET_LABELS, makeClassification, trainTestSplit, type ClassificationDataset, type Point } from '../../lib/datasets'
import { randomSeed } from '../../lib/rng'

type Metric = 'euclidean' | 'manhattan'

function dist(ax: number, ay: number, bx: number, by: number, m: Metric) {
  return m === 'euclidean' ? Math.hypot(ax - bx, ay - by) : Math.abs(ax - bx) + Math.abs(ay - by)
}

/** Returns indices of the k nearest training points (simple sort; n is small). */
function nearest(train: Point[], x: number, y: number, k: number, m: Metric): number[] {
  const d = train.map((p, i) => [dist(x, y, p.x, p.y, m), i] as const)
  d.sort((a, b) => a[0] - b[0])
  return d.slice(0, k).map((e) => e[1])
}

function vote(train: Point[], idx: number[], nClasses: number, weighted: boolean, x: number, y: number, m: Metric) {
  const votes = new Array(nClasses).fill(0)
  for (const i of idx) {
    const w = weighted ? 1 / (dist(x, y, train[i].x, train[i].y, m) + 1e-6) : 1
    votes[train[i].label] += w
  }
  const total = votes.reduce((a, b) => a + b, 0)
  let best = 0
  for (let c = 1; c < nClasses; c++) if (votes[c] > votes[best]) best = c
  return { label: best, confidence: votes[best] / total }
}

export default function KNN() {
  const [dataset, setDataset] = useState<ClassificationDataset>('moons')
  const [noise, setNoise] = useState(0.25)
  const [seed, setSeed] = useState(1)
  const [k, setK] = useState(5)
  const [metric, setMetric] = useState<Metric>('euclidean')
  const [weighted, setWeighted] = useState(false)
  const [extra, setExtra] = useState<Point[]>([])
  const [probe, setProbe] = useState<{ x: number; y: number } | null>({ x: 0.5, y: 0.5 })
  const [brush, setBrush] = useState(0)

  const { train, test } = useMemo(() => {
    const data = makeClassification(dataset, { n: 220, noise, seed })
    return trainTestSplit(data, 0.25)
  }, [dataset, noise, seed])
  const trainAll = useMemo(() => [...train, ...extra], [train, extra])
  const nClasses = dataset === 'gaussian3' ? 3 : 2

  const testAcc = useMemo(() => {
    if (!test.length) return 0
    let ok = 0
    for (const p of test) {
      const idx = nearest(trainAll, p.x, p.y, k, metric)
      if (vote(trainAll, idx, nClasses, weighted, p.x, p.y, metric).label === p.label) ok++
    }
    return ok / test.length
  }, [test, trainAll, k, metric, weighted, nClasses])

  const background = useMemo(
    () =>
      (x: number, y: number): RGB => {
        const idx = nearest(trainAll, x, y, k, metric)
        const { label, confidence } = vote(trainAll, idx, nClasses, weighted, x, y, metric)
        // Fade towards paper where the vote is close.
        return mix([247, 244, 238], classTint(label, 0.55), Math.max(0, (confidence - 1 / nClasses) / (1 - 1 / nClasses)) * 0.8 + 0.2)
      },
    [trainAll, k, metric, weighted, nClasses],
  )

  const probeNeighbors = probe ? nearest(trainAll, probe.x, probe.y, k, metric) : []
  const probeVote = probe ? vote(trainAll, probeNeighbors, nClasses, weighted, probe.x, probe.y, metric) : null

  return (
    <LessonLayout
      title="K-Nearest Neighbors"
      lede="No studying at all! Mochi just remembers every cat friend in the yard — when a new spot appears, she asks the k closest friends to vote."
      story={
        <CatStoryPlayer
          topic="knn"
          live={{ k }}
          liveBadge={`Asking ${k} closest friend${k === 1 ? '' : 's'}`}
        />
      }
      visual={
        <>
          <Plot2D
            id="knn-plot"
            points={[...trainAll, ...test]}
            background={background}
            backgroundResolution={70}
            pointStyle={(_p, i) => (i >= trainAll.length ? { hollow: true, radius: 4 } : {})}
            onPointerDown={(w, e) => {
              if (e.shiftKey || e.button === 2) setExtra((ex) => [...ex, { ...w, label: brush }])
              else setProbe(w)
            }}
            drawOver={(ctx, v) => {
              if (!probe) return
              const px = v.px(probe.x)
              const py = v.py(probe.y)
              ctx.save()
              ctx.strokeStyle = 'rgba(29,40,54,0.55)'
              ctx.lineWidth = 1.25
              ctx.setLineDash([4, 4])
              for (const i of probeNeighbors) {
                ctx.beginPath()
                ctx.moveTo(px, py)
                ctx.lineTo(v.px(trainAll[i].x), v.py(trainAll[i].y))
                ctx.stroke()
              }
              ctx.setLineDash([])
              // Radius circle to the k-th neighbour (euclidean only)
              if (metric === 'euclidean' && probeNeighbors.length) {
                const far = trainAll[probeNeighbors[probeNeighbors.length - 1]]
                ctx.beginPath()
                ctx.arc(px, py, Math.hypot(v.px(far.x) - px, v.py(far.y) - py), 0, Math.PI * 2)
                ctx.strokeStyle = 'rgba(29,40,54,0.3)'
                ctx.stroke()
              }
              ctx.beginPath()
              ctx.arc(px, py, 8, 0, Math.PI * 2)
              ctx.fillStyle = probeVote ? CLASS_HEX[probeVote.label] : INK
              ctx.fill()
              ctx.lineWidth = 3
              ctx.strokeStyle = INK
              ctx.stroke()
              ctx.restore()
            }}
            hint="Click to move the probe · Shift/right-click to add a point"
          />
          <Legend
            items={[
              { color: CLASS_HEX[0], label: 'Class A (train)' },
              { color: CLASS_HEX[1], label: 'Class B (train)' },
              ...(nClasses > 2 ? [{ color: CLASS_HEX[2], label: 'Class C (train)' }] : []),
              { color: '#7f8993', label: 'Test points (hollow)', hollow: true },
            ]}
          />
        </>
      }
      controls={
        <>
          <Select
            id="knn-dataset"
            label="Dataset"
            value={dataset}
            options={(Object.keys(DATASET_LABELS) as ClassificationDataset[]).map((d) => ({ value: d, label: DATASET_LABELS[d] }))}
            onChange={(d) => {
              setDataset(d)
              setExtra([])
            }}
          />
          <Slider id="knn-noise" label="Noise" value={noise} min={0} max={0.8} step={0.05} onChange={setNoise} format={(v) => v.toFixed(2)} />
          <Slider id="knn-k" label="k (neighbours)" value={k} min={1} max={31} step={1} onChange={setK} help="Small k → wiggly, over-fit boundary. Large k → smooth, may under-fit." />
          <Segmented
            id="knn-metric"
            label="Distance"
            value={metric}
            options={[
              { value: 'euclidean', label: 'Euclidean' },
              { value: 'manhattan', label: 'Manhattan' },
            ]}
            onChange={setMetric}
          />
          <Toggle id="knn-weighted" label="Weight votes by 1 / distance" checked={weighted} onChange={setWeighted} />
          <Segmented
            id="knn-brush"
            label="Class for new points"
            value={brush}
            options={Array.from({ length: nClasses }, (_, c) => ({ value: c, label: `Class ${'ABC'[c]}` }))}
            onChange={setBrush}
          />
          <div className="control-row">
            <button type="button" className="btn" id="knn-shuffle" onClick={() => { setSeed(randomSeed()); setExtra([]) }}>
              <ShuffleIcon /> New data
            </button>
            <button type="button" className="btn btn-ghost" id="knn-clear" onClick={() => setExtra([])} disabled={!extra.length}>
              <ResetIcon /> Clear added
            </button>
          </div>
          <hr className="divider" />
          <div className="stats">
            <Stat label="Test acc." value={`${(testAcc * 100).toFixed(1)}%`} />
            <Stat label="Probe" value={probeVote ? `${'ABC'[probeVote.label]} · ${(probeVote.confidence * 100).toFixed(0)}%` : '—'} />
          </div>
        </>
      }
      how={
        <>
          <p>KNN has no training phase. It stores every labelled example. To predict a new point it:</p>
          <ol>
            <li>Measures the distance from the new point to every stored example.</li>
            <li>Picks the <strong>k</strong> closest ones (the dashed lines on the plot).</li>
            <li>Returns the majority label among them. Ties and confidence come from the vote share.</li>
          </ol>
          <p>
            The shaded regions show what the model would predict at every location. Lighter shading means a closer vote.
          </p>
          <Callout>
            <span>
              <strong>Try it:</strong> set k = 1 on the noisy Moons data and look for islands around single noisy points. That's
              over-fitting. Then raise k and watch the islands disappear.
            </span>
          </Callout>
        </>
      }
      math={
        <>
          <InteractiveFormula
            title="How Mochi takes a neighborhood vote"
            tokens={[
              { id: 'yhat', story: 'Winning guess', tex: '\\hat{y}(\\mathbf{x})', label: 'Color chosen for this spot', mlTerm: 'Predicted label (ŷ)', meaning: 'Whichever group gets the most votes from nearby cat friends!', value: probeVote ? `Class ${'ABC'[probeVote.label]}` : '—', tone: 'c' },
              { id: 'eq', story: '= biggest vote of', tex: '= \\arg\\max_c', interactive: false },
              { id: 'sum', story: `k=${k} closest cats`, tex: '\\sum_{i \\in N_k(\\mathbf{x})}', label: 'The nearest neighbors', mlTerm: 'Neighborhood Nₖ(x)', meaning: 'Finds the k dots connected by dashed ruler lines around the probe.', value: probeNeighbors.length && probe ? `farthest=${dist(probe.x, probe.y, trainAll[probeNeighbors[probeNeighbors.length - 1]].x, trainAll[probeNeighbors[probeNeighbors.length - 1]].y, metric).toFixed(2)}` : '—', tone: 'b' },
              { id: 'w', story: weighted ? 'closer counts more' : 'equal 1 vote each', tex: 'w_i', label: 'How loud each vote is', mlTerm: 'Vote weight (wᵢ)', meaning: weighted ? 'Uses 1/distance so right-next-door friends shout louder!' : 'Every neighbor gets 1 fair vote.', value: weighted ? '1 / d' : '1', tone: 'a' },
              { id: 'ind', story: 'matches color c', tex: '\\mathbb{1}[y_i = c]', label: 'Count only matching friends', mlTerm: 'Indicator 𝟙[yᵢ = c]', meaning: 'Equals 1 if neighbor i is in group c, else 0.', value: probeVote ? `${(probeVote.confidence * 100).toFixed(0)}% vote` : '—', tone: 'd' },
            ]}
            substitutedTex={probeVote ? `\\text{Winner: Class ${'ABC'[probeVote.label]}} \\;(${(probeVote.confidence * 100).toFixed(1)}\\% \\text{ of } k=${k} \\text{ cats})` : undefined}
          />
          <Formula tex={metric === 'euclidean' ? 'd_2(\\mathbf{a},\\mathbf{b}) = \\sqrt{\\textstyle\\sum_j (a_j-b_j)^2}' : 'd_1(\\mathbf{a},\\mathbf{b}) = \\textstyle\\sum_j |a_j-b_j|'} caption={metric === 'euclidean' ? 'Straight-line crow-flies ruler distance.' : 'City-block grid walking distance.'} />
        </>
      }
      footer={
        <>
          <StoryCheck
            path="/learn/knn"
            experimentTitle="Watch lonely islands vanish!"
            experimentPrompt="Slide k all the way down to 1 on noisy Moons and spot tiny lonely islands. Now raise k up to 15 and watch the map calm down!"
            liveReaction={
              k === 1
                ? 'At k = 1, Mochi trusts one single neighbor — even a grumpy outlier!'
                : `Asking ${k} friends gives ${(testAcc * 100).toFixed(1)}% accuracy on unseen test dots.`
            }
          />
          <LessonNav currentPath="/learn/knn" />
        </>
      }
    />
  )
}
