import { useMemo, useState } from 'react'
import { LessonLayout } from '../../components/LessonLayout'
import { Plot2D } from '../../components/Plot2D'
import { Formula } from '../../components/Formula'
import { InteractiveFormula } from '../../components/InteractiveFormula'
import { CatStoryPlayer } from '../../components/CatStoryPlayer'
import { LessonNav, StoryCheck } from '../../components/StoryCheck'
import { Callout, Legend, Panel, Segmented, Select, Slider, Stat, Toggle } from '../../components/ui'
import { ShuffleIcon } from '../../components/icons'
import { CLASS_HEX, INK, classTint, mix, type RGB } from '../../lib/colors'
import { DATASET_LABELS, makeClassification, trainTestSplit, type ClassificationDataset } from '../../lib/datasets'
import {
  bayesAccuracy,
  covarianceEllipse,
  fitGaussianBayes,
  predictBayesClass,
  predictBayesDetails,
} from '../../lib/models/naiveBayes'
import { randomSeed } from '../../lib/rng'
import './NaiveBayes.css'

export default function NaiveBayes() {
  const [dataset, setDataset] = useState<ClassificationDataset>('gaussian3')
  const [noise, setNoise] = useState(0.28)
  const [seed, setSeed] = useState(14)
  const [mode, setMode] = useState<'nb' | 'qda'>('nb')
  const [showEllipses, setShowEllipses] = useState(true)
  const [probe, setProbe] = useState<{ x: number; y: number }>({ x: 0.4, y: 0.3 })

  const { train, test } = useMemo(() => {
    const data = makeClassification(dataset, { n: 220, noise, seed })
    return trainTestSplit(data, 0.25)
  }, [dataset, noise, seed])
  const nClasses = dataset === 'gaussian3' ? 3 : 2

  const model = useMemo(() => fitGaussianBayes(train, nClasses, mode), [train, nClasses, mode])
  const trainAcc = useMemo(() => bayesAccuracy(model, train), [model, train])
  const testAcc = useMemo(() => bayesAccuracy(model, test), [model, test])
  const details = useMemo(() => predictBayesDetails(model, probe.x, probe.y), [model, probe])
  const winner = details.reduce((a, b) => (b.posterior > a.posterior ? b : a), details[0])

  const background = useMemo(
    () => (x: number, y: number): RGB => {
      const { label, confidence } = predictBayesClass(model, x, y)
      const strength = Math.max(0, (confidence - 1 / nClasses) / (1 - 1 / nClasses)) * 0.78 + 0.16
      return mix([247, 244, 238], classTint(label, 0.6), strength)
    },
    [model, nClasses],
  )

  return (
    <LessonLayout
      title="Naive Bayes"
      lede="Detective Mochi peeks inside a mystery snack bag! She combines starting odds with simple smell & crinkle clues (pretending each clue is independent) to guess which class wins."
      story={
        <CatStoryPlayer
          topic="naive-bayes"
          live={{ mode }}
          liveBadge={mode === 'nb' ? 'Clues separate (straight oval)' : 'Clues linked (tilted QDA oval)'}
        />
      }
      visual={
        <>
          <Plot2D
            id="nb-plot"
            points={[...train, ...test]}
            background={background}
            backgroundResolution={72}
            pointStyle={(_p, i) => (i >= train.length ? { hollow: true, radius: 4 } : {})}
            onPointerDown={(w) => setProbe(w)}
            draw={(ctx, v) => {
              if (!showEllipses) return
              for (const g of model.classes) {
                const { rx, ry, angle } = covarianceEllipse(g)
                const cx = v.px(g.meanX)
                const cy = v.py(g.meanY)
                const color = CLASS_HEX[g.classLabel % CLASS_HEX.length]
                // Canvas y points down, so negate the math angle.
                ctx.save()
                ctx.translate(cx, cy)
                ctx.rotate(-angle)
                // 2σ ellipse (dashed)
                ctx.beginPath()
                ctx.ellipse(0, 0, rx * 2 * v.scale, ry * 2 * v.scale, 0, 0, Math.PI * 2)
                ctx.strokeStyle = color
                ctx.globalAlpha = 0.62
                ctx.lineWidth = 1.6
                ctx.setLineDash([5, 5])
                ctx.stroke()
                // 1σ ellipse (solid)
                ctx.beginPath()
                ctx.ellipse(0, 0, rx * v.scale, ry * v.scale, 0, 0, Math.PI * 2)
                ctx.globalAlpha = 0.92
                ctx.lineWidth = 2.1
                ctx.setLineDash([])
                ctx.stroke()
                ctx.restore()

                // Mean marker
                ctx.save()
                ctx.strokeStyle = INK
                ctx.lineWidth = 2
                ctx.beginPath()
                ctx.moveTo(cx - 5, cy)
                ctx.lineTo(cx + 5, cy)
                ctx.moveTo(cx, cy - 5)
                ctx.lineTo(cx, cy + 5)
                ctx.stroke()
                ctx.restore()
              }
            }}
            drawOver={(ctx, v) => {
              const px = v.px(probe.x)
              const py = v.py(probe.y)
              ctx.save()
              ctx.beginPath()
              ctx.arc(px, py, 8.5, 0, Math.PI * 2)
              ctx.fillStyle = CLASS_HEX[winner.classLabel % CLASS_HEX.length]
              ctx.fill()
              ctx.lineWidth = 3
              ctx.strokeStyle = INK
              ctx.stroke()
              ctx.restore()
            }}
            hint="Click anywhere to move the probe point"
          />
          <Legend
            items={[
              { color: CLASS_HEX[0], label: 'Class A' },
              { color: CLASS_HEX[1], label: 'Class B' },
              ...(nClasses > 2 ? [{ color: CLASS_HEX[2], label: 'Class C' }] : []),
              { color: '#7f8993', label: '1σ (solid) & 2σ (dashed) contours' },
            ]}
          />
        </>
      }
      controls={
        <>
          <Select
            id="nb-dataset"
            label="Dataset"
            value={dataset}
            options={(Object.keys(DATASET_LABELS) as ClassificationDataset[]).map((d) => ({ value: d, label: DATASET_LABELS[d] }))}
            onChange={setDataset}
          />
          <Slider id="nb-noise" label="Noise" value={noise} min={0.05} max={0.75} step={0.05} onChange={setNoise} format={(v) => v.toFixed(2)} />
          <Segmented
            id="nb-mode"
            label="Covariance assumption"
            value={mode}
            options={[
              { value: 'nb', label: 'Naive Bayes' },
              { value: 'qda', label: 'Full Cov (QDA)' },
            ]}
            onChange={(m) => setMode(m)}
          />
          <Toggle id="nb-ellipses" label="Show 1σ & 2σ ellipses" checked={showEllipses} onChange={setShowEllipses} />
          <div className="control-row">
            <button type="button" className="btn btn-ghost" id="nb-shuffle" onClick={() => setSeed(randomSeed())}>
              <ShuffleIcon /> New data
            </button>
          </div>
          <hr className="divider" />
          <div className="stats">
            <Stat label="Train acc." value={`${(trainAcc * 100).toFixed(1)}%`} />
            <Stat label="Test acc." value={`${(testAcc * 100).toFixed(1)}%`} />
            <Stat label="Probe" value={`Class ${'ABC'[winner.classLabel]}`} />
          </div>
        </>
      }
      how={
        <>
          <p>
            Think of Detective Mochi sniffing a mystery bag. For each possible snack class, she remembers its average spot and
            spread along x and y. <strong>Naive Bayes</strong> makes one cheeky shortcut: it assumes x and y clues are completely
            unrelated, so the bell-curve ovals always stand straight up and down!
          </p>
          <p>
            Flipping to <strong>Full Cov (QDA)</strong> removes that shortcut — now the ovals can tilt to hug diagonal clusters.
            Even with its “naive” guess, Naive Bayes is lightning fast, works great with tiny data, and crushes spam filtering!
          </p>
          <Callout>
            <span>
              <strong>Try it:</strong> choose <em>Two blobs</em> or <em>Moons</em> and flip between <em>Naive Bayes</em> and{' '}
              <em>Full Cov (QDA)</em>. Watch the ovals tilt to follow how x and y move together!
            </span>
          </Callout>
        </>
      }
      math={
        <>
          <InteractiveFormula
            title={`Detective Mochi’s Bayes rule for Class ${'ABC'[winner.classLabel]}`}
            tokens={[
              { id: 'post', story: 'Final guess %', tex: 'P(c \\mid \\mathbf{x})', label: 'Chance the mystery bag is class c after seeing clues', mlTerm: 'Posterior probability', meaning: 'All class chances add up to 100% — highest bar wins!', value: `${(winner.posterior * 100).toFixed(1)}%`, tone: 'c' },
              { id: 'eq', story: '=', tex: '=', interactive: false },
              { id: 'prior', story: 'Starting odds', tex: 'P(c)', label: 'How common class c is before checking clues', mlTerm: 'Prior P(c)', meaning: 'If half your bag is fish treats, starting odds are 0.50.', value: winner.prior.toFixed(3), tone: 'a' },
              { id: 'lik', story: mode === 'nb' ? '× clue 1 × clue 2' : '× linked clues', tex: mode === 'nb' ? 'P(x_1\\mid c)P(x_2\\mid c)' : 'P(\\mathbf{x}\\mid c)', label: mode === 'nb' ? 'Two separate bell-curve clue scores' : 'Combined 2-D tilted bell-curve score', mlTerm: mode === 'nb' ? 'Factored likelihood (naive)' : 'Joint 2-D Gaussian likelihood', meaning: mode === 'nb' ? 'Multiplies smell and crinkle clues separately!' : 'Uses covariance so diagonal correlation tilts the oval.', value: winner.jointLik.toExponential(2), tone: 'b' },
              { id: 'ev', story: '÷ all classes', tex: '/\\, P(\\mathbf{x})', label: 'Divides by total score of all classes', mlTerm: 'Evidence P(x)', meaning: 'Makes every class percentage add cleanly to 100%.', value: details.reduce((s, d) => s + d.unnorm, 0).toExponential(2), tone: 'ink' },
            ]}
            substitutedTex={`P(${'ABC'[winner.classLabel]} \\mid \\mathbf{x}) = \\frac{${winner.prior.toFixed(2)} \\times ${winner.jointLik.toExponential(1)}}{${details.reduce((s, d) => s + d.unnorm, 0).toExponential(1)}} = ${(winner.posterior * 100).toFixed(1)}\\%`}
          />
          <Formula tex={'\\mathcal{N}(x_j \\mid \\mu_{cj}, \\sigma_{cj}^2)'} caption="Each single clue is scored on a smooth bell curve centered at μ with width σ." />
        </>
      }
      footer={
        <div style={{ marginTop: 18 }}>
          <Panel
            title={`Step-by-step Bayes clues at probe (${probe.x.toFixed(2)}, ${probe.y.toFixed(2)})`}
            actions={<span className="badge">{mode === 'nb' ? 'Straight ovals (naive)' : 'Tilted ovals (QDA)'}</span>}
          >
            <div className="bayes-table-wrap">
              <table className="bayes-table">
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>Prior P(c)</th>
                    {mode === 'nb' ? (
                      <>
                        <th>P(x₁ | c)</th>
                        <th>P(x₂ | c)</th>
                      </>
                    ) : (
                      <th>Joint P(x | c)</th>
                    )}
                    <th>P(c) · P(x | c)</th>
                    <th>Posterior P(c | x)</th>
                  </tr>
                </thead>
                <tbody>
                  {details.map((d) => {
                    const color = CLASS_HEX[d.classLabel % CLASS_HEX.length]
                    return (
                      <tr key={d.classLabel}>
                        <td>
                          <span className="bayes-class-chip">
                            <i style={{ background: color }} />
                            Class {'ABC'[d.classLabel]}
                          </span>
                        </td>
                        <td className="mono">{d.prior.toFixed(3)}</td>
                        {mode === 'nb' ? (
                          <>
                            <td className="mono">{d.likX?.toFixed(4)}</td>
                            <td className="mono">{d.likY?.toFixed(4)}</td>
                          </>
                        ) : (
                          <td className="mono">{d.jointLik.toExponential(2)}</td>
                        )}
                        <td className="mono">{d.unnorm.toExponential(2)}</td>
                        <td>
                          <div className="bayes-bar">
                            <div className="bayes-bar-track">
                              <div className="bayes-bar-fill" style={{ width: `${(d.posterior * 100).toFixed(1)}%`, background: color }} />
                            </div>
                            <span className="mono" style={{ fontWeight: d.classLabel === winner.classLabel ? 600 : 400 }}>
                              {(d.posterior * 100).toFixed(1)}%
                            </span>
                          </div>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </Panel>
          <StoryCheck
            path="/learn/naive-bayes"
            experimentTitle="Move Detective Mochi’s clue pin!"
            experimentPrompt="Click anywhere on the plot to move the probe dot and watch the probability bars below update live. Then flip to Full Cov (QDA) to see the ovals tilt!"
            liveReaction={`Current guess at (${probe.x.toFixed(1)}, ${probe.y.toFixed(1)}): Class ${'ABC'[winner.classLabel]} (${(winner.posterior * 100).toFixed(1)}%) using ${mode === 'nb' ? 'straight naive ovals' : 'tilted QDA ovals'}.`}
          />
          <LessonNav currentPath="/learn/naive-bayes" />
        </div>
      }
    />
  )
}
